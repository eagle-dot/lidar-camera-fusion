import numpy as np
from tracking.tracker import Tracker

def main():
    t=Tracker(); ids=[]
    for k in range(100):
        a=t.update(k*.05,[[10+k*.05*8,2],[0,20]])
        ids.append(a[0].id)
    assert len(set(ids))==1 and a[0].confirmed
    assert abs(a[0].speed-8)<.1 and a[1].speed<.1
    old=a[0].id
    for k in range(100,105): t.update(k*.05,[])
    a=t.update(5.25,[[52,2]])
    assert a[0].id==old
    for k in range(106,116): t.update(k*.05,[])
    assert not t.tracks
    try: t.update(5.75,[])
    except ValueError: pass
    else: raise AssertionError('duplicate timestamp accepted')
    print('World tracker: PASS')
if __name__=='__main__': main()
