"""Compact tree JSON with streaming scans and a disk-only offset index."""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading


def iter_json_array(path, field="nodes"):
    """Stream a legacy or current nodes array, retaining at most one record."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as stream:
        buffer = ""
        while True:
            chunk = stream.read(65536)
            buffer += chunk
            match = (re.search(r'"' + re.escape(field) + r'"\s*:\s*\[', buffer)
                     if field is not None else re.search(r'^\s*\[', buffer))
            if match is None and buffer.lstrip().startswith("["):
                match = re.search(r'^\s*\[', buffer)
            if match:
                buffer = buffer[match.end():]
                break
            if not chunk:
                return
            if len(buffer) > 131072:
                raise ValueError(f"JSON array header not found: {path}")
        while True:
            buffer = buffer.lstrip(" \t\r\n,")
            if buffer.startswith("]"):
                return
            try:
                record, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = stream.read(65536)
                if not chunk:
                    raise ValueError(f"Truncated JSON array: {path}")
                buffer += chunk
                continue
            yield record
            buffer = buffer[end:]


def iter_json_nodes(path):
    yield from iter_json_array(path, "nodes")


class DiskTreeIndex:
    """No full-tree cache. Metadata and offsets each occupy one JSON file.

    Offset entries have fixed width so one node can be sought without loading
    the offset array. Tree rewrites stream unchanged records past a bounded
    set of updates (one expansion and its ancestor path).
    """

    FORMAT = "compact-stream-v3"
    HEADER_SIZE = 256
    SLOT_SIZE = 24

    def __init__(self, directory, filename="tree_state.json"):
        self.directory = os.path.abspath(directory)
        self.path = os.path.join(self.directory, filename)
        self.offset_path = os.path.join(self.directory, "tree_offsets.json")
        self._lock = threading.RLock()

    @staticmethod
    def _normalize(record, node_id_field="node_id"):
        population = node_id_field == "population_node_id"
        node_id = record.get(node_id_field, record.get("node_id", record.get("population_node_id")))
        parent = record.get("parent_population_node_id" if population else "parent_node_id",
                            record.get("parent_node_id" if population else "parent_population_node_id"))
        item = {"node_id": int(node_id), "parent_node_id": parent,
                "depth": int(record.get("depth", 0)), "Q": float(record.get("Q", 0)),
                "visits": int(record.get("visits", 1))}
        for key in ("expanded_recipe_ids", "stagnation_iteration"):
            if key in record:
                item[key] = record[key]
        return item

    @staticmethod
    def _aliases(record):
        item = dict(record)
        item["population_node_id"] = item["node_id"]
        item["parent_population_node_id"] = item["parent_node_id"]
        return item

    def header(self):
        with self._lock:
            try:
                with open(self.path, encoding="utf-8") as stream:
                    prefix = stream.read(65536)
            except FileNotFoundError:
                return {"root_id": None}
            match = re.search(r'"root_id"\s*:\s*(null|-?\d+)', prefix)
            root = json.loads(match.group(1)) if match else None
            if not re.search(r'"format"\s*:\s*"compact-stream-v3"', prefix):
                self._rewrite(root, (self._normalize(item) for item in iter_json_nodes(self.path)))
            return {"root_id": root}

    def _offsets_valid(self):
        try:
            stat = os.stat(self.path)
            with open(self.offset_path, encoding="ascii") as stream:
                header = stream.read(self.HEADER_SIZE)
            size = re.search(r'"size":\s*(\d+)', header)
            mtime = re.search(r'"mtime":\s*(\d+)', header)
            return (size is not None and mtime is not None
                    and int(size.group(1)) == stat.st_size
                    and int(mtime.group(1)) == stat.st_mtime_ns)
        except FileNotFoundError:
            return False

    def get(self, node_id):
        with self._lock:
            header = self.header()
            if not self._offsets_valid():
                self._rewrite(header["root_id"], self._raw_nodes())
            with open(self.offset_path, encoding="ascii") as stream:
                stream.seek(self.HEADER_SIZE + int(node_id) * self.SLOT_SIZE)
                value = stream.read(self.SLOT_SIZE - 1).strip()
            if not value.isdigit():
                raise KeyError(node_id)
            with open(self.path, encoding="ascii") as stream:
                stream.seek(int(value))
                item = json.loads(stream.readline().rstrip(",\r\n"))
            if int(item["node_id"]) != int(node_id):
                raise KeyError(node_id)
            return self._aliases(item)

    def _raw_nodes(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="ascii") as stream:
            next(stream)
            for line in stream:
                line = line.strip().rstrip(",")
                if line == "]}":
                    break
                if line:
                    yield json.loads(line)

    def iter_nodes(self):
        self.header()
        for item in self._raw_nodes():
            yield self._aliases(item)

    def children(self, parent_id):
        for item in self.iter_nodes():
            if item["parent_node_id"] == parent_id:
                yield item

    def load(self, node_id_field="node_id"):
        return {**self.header(), "nodes": self.iter_nodes()}

    def _rewrite(self, root_id, records):
        os.makedirs(self.directory, exist_ok=True)
        tree_fd, tree_temp = tempfile.mkstemp(prefix=".tree_", dir=self.directory)
        index_fd, index_temp = tempfile.mkstemp(prefix=".offsets_", dir=self.directory)
        try:
            with os.fdopen(tree_fd, "w", encoding="ascii", newline="\n") as tree, \
                    os.fdopen(index_fd, "w+", encoding="ascii", newline="\n") as offsets:
                tree.write(json.dumps({"format": self.FORMAT, "root_id": root_id})[:-1]
                           + ', "nodes": [\n')
                offsets.write(" " * self.HEADER_SIZE)
                slots = 0
                count = 0
                for item in records:
                    if count:
                        tree.write(",\n")
                    position = tree.tell()
                    tree.write(json.dumps(item, ensure_ascii=True, separators=(",", ":")))
                    node_id = int(item["node_id"])
                    while slots <= node_id:
                        offsets.seek(self.HEADER_SIZE + slots * self.SLOT_SIZE)
                        offsets.write(f"{'null':>23},")
                        slots += 1
                    offsets.seek(self.HEADER_SIZE + node_id * self.SLOT_SIZE)
                    offsets.write(f"{position:>23},")
                    count += 1
                tree.write("\n]}\n")
                tree.flush()
                stat = os.fstat(tree.fileno())
                offsets.seek(self.HEADER_SIZE + slots * self.SLOT_SIZE)
                offsets.write("null]}")
                prefix = '{"size":' + str(stat.st_size) + ',"mtime":' + str(stat.st_mtime_ns) + ',"offsets":['
                offsets.seek(0)
                offsets.write(prefix.ljust(self.HEADER_SIZE))
            # Windows may finalize the timestamp when the handle closes.
            stat = os.stat(tree_temp)
            with open(index_temp, "r+", encoding="ascii") as offsets:
                prefix = '{"size":' + str(stat.st_size) + ',"mtime":' + str(stat.st_mtime_ns) + ',"offsets":['
                offsets.write(prefix.ljust(self.HEADER_SIZE))
            os.replace(tree_temp, self.path)
            os.replace(index_temp, self.offset_path)
        finally:
            for path in (tree_temp, index_temp):
                if os.path.exists(path):
                    os.remove(path)

    def write(self, root_id, nodes, node_id_field="node_id"):
        with self._lock:
            self.header()
            updates = {int(item.get(node_id_field, item.get("node_id"))):
                       self._normalize(item, node_id_field) for item in nodes}

            def merged():
                for item in self._raw_nodes():
                    yield updates.pop(int(item["node_id"]), item)
                yield from updates.values()

            self._rewrite(root_id, merged())


class DiskNodeMapping:
    """A mapping view retaining only changes on the current ancestor path."""

    def __init__(self, index, updates):
        self.index, self.updates = index, dict(updates)

    def __getitem__(self, key):
        key = int(key)
        return self.updates[key] if key in self.updates else self.index.get(key)

    def __setitem__(self, key, value):
        self.updates[int(key)] = value

    def __contains__(self, key):
        return self.get(key) is not None

    def get(self, key, default=None):
        if key is None:
            return default
        try:
            return self[key]
        except KeyError:
            return default

    def setdefault(self, key, default):
        value = self.get(key, default)
        self[key] = value
        return value

    def values(self):
        for item in self.index.iter_nodes():
            yield self.updates.get(int(item["node_id"]), item)
        for key, item in self.updates.items():
            try:
                self.index.get(key)
            except KeyError:
                yield item


class PendingJsonBatch:
    """One append journal per store, rather than RAM-held node snapshots."""

    def __init__(self, directory):
        self.path = os.path.join(directory, "pending_nodes.jsonl")

    def append(self, record):
        with open(self.path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def records(self):
        try:
            with open(self.path, encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        except FileNotFoundError:
            return

    def export(self, path):
        fd, temporary = tempfile.mkstemp(prefix=".batch_", dir=os.path.dirname(path))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write('{"nodes":[\n')
                for index, record in enumerate(self.records()):
                    if index:
                        stream.write(",\n")
                    json.dump(record, stream, ensure_ascii=False)
                stream.write("\n]}\n")
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def clear(self):
        with open(self.path, "w", encoding="utf-8"):
            pass
