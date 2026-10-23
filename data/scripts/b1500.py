import numpy as np, re
def read_b1500(path, block=0):
    """Parse Keysight B1500 EasyEXPERT csv export. Returns (names, array) for given data block."""
    blocks=[]; names=None; rows=[]
    with open(path, encoding='utf-8-sig', errors='replace') as fh:
        for line in fh:
            if line.startswith('DataName'):
                if names is not None: blocks.append((names, np.array(rows,float))); rows=[]
                names=[s.strip() for s in line.split(',')[1:]]
            elif line.startswith('DataValue'):
                rows.append([float(s) for s in line.split(',')[1:]])
    if names is not None: blocks.append((names, np.array(rows,float)))
    return blocks
def meta(path):
    d={}
    with open(path, encoding='utf-8-sig', errors='replace') as fh:
        for line in fh:
            if line.startswith(('SetupTitle','TestParameter','MetaData')):
                p=[s.strip() for s in line.rstrip('\n').split(',')]
                d[p[0]+':'+p[1]]=p[2:]
            if line.startswith('DataName'): break
    return d
