"""Utilidades compartidas por los controladores (solo biblioteca estándar)."""
import math
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def arg_int(name, default=0):
    for a in sys.argv[1:]:
        if a.startswith(name + "="):
            return int(a.split("=", 1)[1])
    return default
