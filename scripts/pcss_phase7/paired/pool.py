"""Switch the unchanged P6 supplier at D01 boundaries. Bind each accepted ROI to A03."""
from tools.exp18.common import require,sha256,write_json_exclusive
from scripts.pcss_phase6b.engine.prefetch import ReplayPool as OriginalPool
from scripts.pcss_phase7.stages.inputs import REPLAY,P6


def coefficient(window,epoch):
    require(window in ([1,80],[41,120]) and 1<=epoch<=200,"D01 clock")
    first,last=window
    if epoch<first or epoch>=last:
        return 0.
    return 24.*min(1.,(last-epoch)/20.)


class Pool:
    """An isolated supplier for each segment. Never speculates across decoder shutdown."""
    def __init__(self,root,pin,out,arm,*,policy,qual,plan=None,plan_sha=None,**options):
        self.policy,self.qual=policy,qual
        require(root==P6/"rs_a0_42_merged01" and pin==REPLAY[42][0] and arm==policy["arm"],"Paired factory")
        if arm=="pcss":
            require(plan==P6/"rs_plan_a0_42_01" and plan_sha==REPLAY[42][1],"D01 plan binding")
        else:
            require(arm=="j0" and plan is None and plan_sha is None,"D03 base")
        self.root,self.pin,self.out,self.options=root,pin,out,options
        self.current=None
        self.history=[]
        self.next=None
        self.last=options.get("last_epoch",200)
        self.closed=False

    def __enter__(self):
        require(not self.closed and not self.out.exists() and self.out.resolve()==self.out,"New paired supply directory")
        self.out.mkdir()
        return self

    def _stop(self):
        if self.current:
            self.current.close()
            self.history[-1]["sha256"]=sha256(self.current.out/"POOL.json")
            self.current=None

    def _select(self,epoch,*,single=False):
        require(not self.closed and 1<=epoch<=200,"New epoch")
        window=self.policy["window"]
        active=window is None or coefficient(window,epoch)>0
        arm="pcss" if active else "j1"
        if self.current and self.current.spec["arm"]==arm and (single or self.current.last_epoch>=epoch):
            return
        self._stop()
        name=f"b{len(self.history):02d}"
        until=max(epoch,self.last)
        if window is not None:
            if active:
                until=min(until,window[1]-1)
            elif epoch<window[0]:
                until=min(until,window[0]-1)
        require(until>=epoch,"Invalid supply segment")
        self.history.append(dict(arm=arm,first=epoch,last=until,name=name))
        opts=dict(self.options,last_epoch=until)
        self.current=OriginalPool(self.root,self.pin,self.out/name,arm,**opts,
                     plan=P6/"rs_plan_a0_42_01" if active else None,plan_sha=REPLAY[42][1] if active else None)
        self.current.__enter__()

    def _bind(self,epoch,packet,selected):
        if self.policy["arm"]=="pcss":
            if coefficient(self.policy["window"],epoch)==0.:
                require(not any(selected) and packet["auxiliary"] is None,"Dormant decoder acquired N")
            return packet,selected
        require(packet["auxiliary"] is not None,"Missing local supply")
        # Decoder credit remains zero. Local supervision is accounted for in a separate clock.
        return packet,[0]*6

    def epoch(self,epoch0):
        epoch=epoch0+1
        require(epoch<=self.last and self.next in (None,epoch),"Paired epoch order")
        self._select(epoch)
        for packet,selected in self.current.epoch(epoch0):
            yield self._bind(epoch,packet,selected)
        self.next=epoch+1

    def first_batch(self,epoch0):
        self._select(epoch0+1,single=True)
        return self._bind(epoch0+1,*self.current.first_batch(epoch0))

    def assert_idle(self):
        require(not self.closed and self.current is not None,"Pool not active")
        self.current.assert_idle()

    def __exit__(self,exc_type,exc_value,traceback):
        self._stop()
        self.closed=True
        write_json_exclusive(self.out/"POOL.json",dict(status="PASS" if exc_type is None else "INCOMPLETE",
                             native=self.pin,plan=REPLAY[42][1],segments=self.history,task=self.policy["task"]))
