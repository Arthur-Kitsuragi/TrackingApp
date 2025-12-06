import os.path
import cv2

def get_params():
    with open("../configuration", "r") as f:
        #resolution = None
        paths = []
        for line in f:
            line = line.strip()
            arg, value = line.split("=")
            # if arg == "resolution":
            #     _res = value.split("x")
            #     resolution = (int(_res[0]), int(_res[1]))
            if arg == "path":
                paths.append(value)
        return paths

def read_reference():
    references = {}
    paths = get_params()
    for path in paths:
        if os.path.isdir("../" + path):
            files = os.listdir("../" + path)
            for fname in files:
                full = os.path.join("../" + path, fname)
                if os.path.isfile(full):
                    img = cv2.imread(str(full))
                    references[fname] = img
    return references