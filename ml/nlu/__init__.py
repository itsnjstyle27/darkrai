"""Darkrai's own language-understanding model.

A small model that turns a task into a *frame*: an intent/operation label plus
word-level slot tags. Deterministic code (``backend/agent/executor/frame_compiler.py``)
turns frames into tool inputs and rejects anything it cannot fully account for.
"""
