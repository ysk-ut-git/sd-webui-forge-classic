import os; src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"adetailer_sim.py")).read(); src=src[:src.index("A.get_models=None")]; exec(compile(src,"ad_cmp.py","exec"))
S_=shared.state; ob=type(S_).begin
def grid(cells,hr,n_iter=1,tabs=2,faces_=(3,1,2,3)):
    allp=[]; ob(S_,job="grid"); S_.job_count=cells*n_iter
    type(S_).begin=lambda s,job="":None
    for c in range(cells): _run("g",nface=faces_[c%4],n_iter=n_iter,hr=hr,tabs=tabs); allp+=[x[0] for x in PROG]
    type(S_).begin=ob
    print("@@ grid",cells,"hr",hr,"iter",n_iter,"back",sum(y<x-1e-9 for x,y in zip(allp,allp[1:])),"end",allp[-1],S_.job_no,S_.job_count)
grid(3,True); grid(4,False,2); grid(2,True,2,1)
