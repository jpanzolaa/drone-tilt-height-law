"""Builds protos/Mavic2ProR.proto from the official Webots R2027a model of the DJI Mavic 2 Pro.

The only physical change is the torque limit of the four motors (maxTorque 30 -> 600). With the original value the
rotors cannot change speed faster than about 50 rad/s^2, and the attitude becomes unstable with noise.
The original file is distributed under the Webots assets license, so it is downloaded and not included here."""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/cyberbotics/webots/R2027a/"
DIR = BASE + "projects/robots/dji/mavic/protos/"
URL = DIR + "Mavic2Pro.proto"
s = urllib.request.urlopen(URL, timeout=60).read().decode("utf8")
assert s.count("PROTO Mavic2Pro [") == 1 and s.count("maxTorque 30") == 4, "unexpected model file"
s = s.replace("PROTO Mavic2Pro [", "PROTO Mavic2ProR [").replace("maxTorque 30", "maxTorque 600")
s = s.replace("webots://", BASE).replace('"Mavic2Pro/meshes/', '"' + DIR + "Mavic2Pro/meshes/")   # absolute addresses
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Mavic2ProR.proto")
with open(out, "w", encoding="utf8", newline="\n") as f:
    f.write(s)
print("->", out)
