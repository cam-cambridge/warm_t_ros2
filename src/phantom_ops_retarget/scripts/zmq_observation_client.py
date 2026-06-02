#!/usr/bin/env python3
"""Minimal ZMQ client that requests one observation from the rollout node."""

import json

import zmq

# Must match the server's bind address in lerobot_rollout_node.py.
# Note: ipc:// uses a relative path, so run this from the same working
# directory the node was launched from (the workspace root).
ENDPOINT = "ipc:///home/liyouzhou/study/phantom_ops_ros2/lerobot_rollout.sock"


def main():
    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect(ENDPOINT)

    request = json.dumps({"type": "observation"})
    print(f"Sending: {request}")
    socket.send_string(request)

    reply = socket.recv_multipart()
    meta = json.loads(reply[0].decode("utf-8"))
    print("Metadata:")
    print(json.dumps(meta, indent=2))
    if len(reply) > 1:
        print(f"D405 image bytes: {len(reply[1])}")
    if len(reply) > 2:
        print(f"D415 image bytes: {len(reply[2])}")

    socket.close()
    context.term()


if __name__ == "__main__":
    main()
