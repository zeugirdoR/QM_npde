from qiskit_ibm_runtime import QiskitRuntimeService
import logging
logging.disable(logging.CRITICAL)
def connect():
 s=QiskitRuntimeService(name="droplet-open")
 assert [i["plan"] for i in s.instances() if i["crn"]==s.active_instance()]==["open"], "Open Plan only"
 b=s.backend("ibm_kingston")
 assert b.name=="ibm_kingston"
 st=b.status()
 print('IBM Open Plan,',b.name,st.operational,st.pending_jobs,st.status_msg,flush=True)
 u=s.usage()
 print('usage fields',list(u.keys()))
 print('usage numbers',{k:v for k,v in u.items() if isinstance(v,(int,float))},flush=True)
 return s,b,u
if __name__=='__main__':
 try:connect()
 except Exception as exc:
  print('IBM connection problem',type(exc).__name__,type(exc.__context__).__name__)
  raise SystemExit(1)
