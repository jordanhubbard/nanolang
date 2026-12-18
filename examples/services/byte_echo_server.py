#!/usr/bin/env python3
"""I accept one loopback TCP connection, echo one byte and exit.

Peer for socket_service_client.nano: python3 byte_echo_server.py [port]
"""
import socket
import sys

port = int(sys.argv[1]) if len(sys.argv) > 1 else 47070
with socket.create_server(("127.0.0.1", port)) as server:
    connection, _ = server.accept()
    with connection:
        data = connection.recv(1)
        connection.sendall(data)
