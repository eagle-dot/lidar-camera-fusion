from collections import Counter
from examples.evaluate_tracking import associate,identity_counts,reference_velocity,stats

def main():
    assert associate([[0,0],[2,0]],[[1,0],[-1,0]],1.1)==[(0,1),(1,0)]
    assert associate([],[[0,0]],2)==[]
    assert identity_counts(Counter({(1,'a'):3,(2,'a'):2}),5,5)==(3,2,2)
    assert identity_counts(Counter(),0,2)==(0,0,2)
    a=dict(prev='p',next='n',translation=[1,0,0],sample_token='s')
    tables=dict(sample_annotation={'p':dict(translation=[0,0,0],sample_token='p'),'n':dict(translation=[2,0,0],sample_token='n')},sample={'p':dict(timestamp=0),'n':dict(timestamp=1000000)})
    assert list(reference_velocity(a,tables))==[2,0]
    assert stats([-2,2])['rmse']==2
    print('Tracking evaluation: PASS')
if __name__=='__main__':main()
