#!/usr/bin/env python3
"""
Face Sorter GUI — ArcFace AI · Elegant Light Theme · 4K Windows
================================================================
Requirements:
    pip install insightface onnxruntime opencv-python scikit-learn numpy Pillow scipy
"""

import cv2, numpy as np, os, shutil, threading, queue, itertools, urllib.request, zipfile
from pathlib import Path
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from scipy.spatial.distance import cdist
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ── DPI awareness (before any Tk window) ─────────────────────────────────────
try:
    from ctypes import windll
    windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass

_rt = tk.Tk(); _rt.withdraw()
_DPI = _rt.winfo_fpixels("1i"); _rt.destroy()
SCALE = max(1.0, _DPI / 96.0)

def S(px):             return max(1, round(px * SCALE))
def F(pt, w="normal"): return ("Segoe UI", max(8, round(pt * SCALE / 1.33)), w)

# ── Light Elegant Palette ─────────────────────────────────────────────────────
BG          = "#F5F4F0"      # warm off-white page
SIDEBAR_BG  = "#FFFFFF"      # pure white sidebar
CARD_BG     = "#FFFFFF"      # white cards
HEADER_BG   = "#1C1C2E"      # deep navy header bar
PANEL_STRIPE= "#F0EEF8"      # soft lavender stripe

ACCENT      = "#4A3AFF"      # indigo primary
ACCENT_HVR  = "#3328CC"      # darker indigo hover
ACCENT2     = "#00B09B"      # teal
ACCENT3     = "#F57C00"      # amber

TEXT        = "#1C1C2E"      # near-black
TEXT2       = "#4A4A6A"      # mid grey
TEXT3       = "#9090B0"      # light muted

OK          = "#1E8A50"      # green
OK_BG       = "#E8F5EE"
WARN        = "#B86E00"      # amber
ERR         = "#C0243C"      # red

BORDER      = "#DDD9F0"      # lavender border
BORDER2     = "#C8C4E0"      # slightly darker

MERGE_Y     = "#1E8A50"
MERGE_N     = "#C0243C"

# ── ArcFace model paths ───────────────────────────────────────────────────────
INSIGHTFACE_DIR = Path.home() / ".insightface" / "models" / "buffalo_l"
ARCFACE_URL     = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
ARCFACE_ONNX    = INSIGHTFACE_DIR / "w600k_r50.onnx"
DET_ONNX        = INSIGHTFACE_DIR / "det_10g.onnx"
IMAGE_EXTS      = {".jpg",".jpeg",".png",".bmp",".tiff",".webp"}

def ensure_model(log_cb=None):
    if ARCFACE_ONNX.exists() and DET_ONNX.exists(): return True
    INSIGHTFACE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = INSIGHTFACE_DIR / "buffalo_l.zip"
    if log_cb: log_cb("⬇  Downloading ArcFace buffalo_l (~200 MB) — first run only…","warn")
    try:
        prev=[0]
        def _prog(count, block, total):
            pct=min(100,count*block*100//(total or 1))
            if pct!=prev[0] and pct%10==0:
                if log_cb: log_cb(f"   {pct}% downloaded…","warn")
                prev[0]=pct
        urllib.request.urlretrieve(ARCFACE_URL, zip_path, _prog)
        with zipfile.ZipFile(zip_path,"r") as z: z.extractall(INSIGHTFACE_DIR.parent)
        zip_path.unlink(missing_ok=True)
        if log_cb: log_cb("✓  Model ready.","ok")
        return True
    except Exception as e:
        if log_cb: log_cb(f"✗  Download failed: {e}","err")
        return False

import onnxruntime as ort

class ArcFaceEmbedder:
    INPUT_SIZE=(640,640); FACE_SIZE=(112,112)
    def __init__(self):
        opts=ort.SessionOptions()
        opts.inter_op_num_threads=4; opts.intra_op_num_threads=4
        opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        pr=["CPUExecutionProvider"]
        self.det  = ort.InferenceSession(str(DET_ONNX),  opts, providers=pr)
        self.emb  = ort.InferenceSession(str(ARCFACE_ONNX), opts, providers=pr)
        self.di   = self.det.get_inputs()[0].name
        self.ei   = self.emb.get_inputs()[0].name
        self.dout = [o.name for o in self.det.get_outputs()]

    def detect(self, img, thresh=0.5):
        oh,ow=img.shape[:2]
        inp=cv2.resize(img,self.INPUT_SIZE).astype(np.float32)
        inp=(inp-127.5)/128.0; inp=inp.transpose(2,0,1)[np.newaxis]
        outs=self.det.run(self.dout,{self.di:inp})
        scores=boxes=None
        for o in outs:
            o=np.squeeze(o)
            if o.ndim==1 and scores is None: scores=o
            elif o.ndim==2 and o.shape[1]==4 and boxes is None: boxes=o
        if scores is None or boxes is None: return []
        sx=ow/self.INPUT_SIZE[0]; sy=oh/self.INPUT_SIZE[1]
        res=[]
        for i,sc in enumerate(scores.flatten()):
            if float(sc)<thresh: continue
            x1,y1,x2,y2=boxes[i]
            x1=max(0,int(x1*sx)); y1=max(0,int(y1*sy))
            x2=min(ow,int(x2*sx)); y2=min(oh,int(y2*sy))
            if x2>x1 and y2>y1: res.append((x1,y1,x2,y2))
        res.sort(key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True)
        return res

    def embed(self, img, box):
        x1,y1,x2,y2=box
        face=img[y1:y2,x1:x2]
        if face.size==0: return None
        face=cv2.resize(face,self.FACE_SIZE)
        face=cv2.cvtColor(face,cv2.COLOR_BGR2RGB).astype(np.float32)
        face=(face-127.5)/128.0; face=face.transpose(2,0,1)[np.newaxis]
        emb=self.emb.run(None,{self.ei:face})[0].flatten()
        n=np.linalg.norm(emb)
        return (emb/n).astype(np.float32) if n>0 else emb

def load_image(path):
    try:
        img=Image.open(path).convert("RGB")
        return cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR)
    except: return None

def visual_feature(img):
    t=cv2.resize(img,(224,224)); hsv=cv2.cvtColor(t,cv2.COLOR_BGR2HSV)
    f=[]
    for ch,bins,r in [(0,32,(0,180)),(1,16,(0,256)),(2,8,(0,256))]:
        f.extend(cv2.calcHist([hsv],[ch],None,[bins],list(r)).flatten())
    gray=cv2.cvtColor(t,cv2.COLOR_BGR2GRAY)
    f.extend(cv2.calcHist([gray],[0],None,[64],[0,256]).flatten())
    edges=cv2.Canny(gray,50,150).astype(np.float32)/255.0
    H,W=edges.shape
    for r in range(4):
        for c in range(4):
            f.append(edges[r*H//4:(r+1)*H//4,c*W//4:(c+1)*W//4].mean())
    v=np.array(f,dtype=np.float32); n=np.linalg.norm(v)
    return v/n if n>0 else v

def agglomerative_cluster(embeddings, threshold):
    if len(embeddings)==0: return []
    if len(embeddings)==1: return [0]
    X=np.vstack(embeddings).astype(np.float32)
    dist=np.clip(cdist(X,X,metric="cosine").astype(np.float64),0,2)
    clf=AgglomerativeClustering(n_clusters=None,metric="precomputed",
                                linkage="average",distance_threshold=threshold)
    return list(clf.fit_predict(dist))

def build_output(base, paths, labels, modes):
    out=Path(base)/"_sorted"; out.mkdir(exist_ok=True)
    lti,ltm={},{}
    for p,l,m in zip(paths,labels,modes):
        tag="Unmatched" if l==-1 else f"{'Person' if m=='face' else 'Group'}_{l+1}"
        lti.setdefault(tag,set()).add(p); ltm[tag]=m
    ltf={}
    for tag,ps in lti.items():
        sub=out/tag; sub.mkdir(exist_ok=True)
        for src in ps:
            dst=sub/Path(src).name
            if not dst.exists(): shutil.copy2(src,dst)
        ltf[tag]=sub
    return lti,ltf,ltm,out

# ══════════════════════════════════════════════════════════════════════════════
#  MERGE DIALOG
# ══════════════════════════════════════════════════════════════════════════════
class MergeDialog(tk.Toplevel):
    def __init__(self, parent, face_tags, lti, ltf, image_paths, previews):
        super().__init__(parent)
        self.lti=lti; self.ltf=ltf
        self.image_paths=image_paths; self.previews=previews
        self._refs=[]; self.merge_map={t:t for t in lti}
        candidates=sorted([t for t in face_tags if t!="Unmatched"],
                          key=lambda t:len(lti.get(t,set())))
        self.pairs=list(itertools.combinations(candidates,2)); self.pair_idx=0
        self.title("Merge Review — Same Person?")
        self.configure(bg=BG)
        sw,sh=parent.winfo_screenwidth(),parent.winfo_screenheight()
        W,H=min(S(1000),sw-S(60)),min(S(740),sh-S(60))
        self.geometry(f"{W}x{H}+{(sw-W)//2}+{(sh-H)//2}")
        self.grab_set(); self.protocol("WM_DELETE_WINDOW",self._finish)
        self._build(); self._show()

    def _build(self):
        # header
        hdr=tk.Frame(self,bg=HEADER_BG,pady=S(14)); hdr.pack(fill="x")
        tk.Label(hdr,text="🔍  Merge Review",bg=HEADER_BG,fg="white",
                 font=F(15,"bold"),padx=S(20)).pack(side="left")
        self.lbl_prog=tk.Label(hdr,text="",bg=HEADER_BG,fg="#A0A0C0",font=F(10))
        self.lbl_prog.pack(side="left",padx=S(10))
        tk.Button(hdr,text="⏭  Done / Skip Rest",bg="#2E2E4E",fg="#A0A0C0",
                  font=F(10),relief="flat",bd=0,cursor="hand2",
                  padx=S(14),pady=S(6),activebackground="#3E3E5E",
                  command=self._finish).pack(side="right",padx=S(14))

        tk.Label(self,
                 text="Compare face samples from each cluster. Press  Y / Enter = Same person  ·  N / Esc = Different  ·  S = Skip",
                 bg=BG,fg=TEXT2,font=F(10),pady=S(10)).pack()
        tk.Frame(self,bg=BORDER,height=S(1)).pack(fill="x",padx=S(20))

        # panels
        mid=tk.Frame(self,bg=BG); mid.pack(fill="both",expand=True,padx=S(16),pady=S(12))
        mid.columnconfigure(0,weight=1); mid.columnconfigure(2,weight=0); mid.columnconfigure(4,weight=1)
        mid.rowconfigure(0,weight=1)

        self.lp=tk.Frame(mid,bg=CARD_BG,highlightbackground=ACCENT,highlightthickness=S(2))
        self.lp.grid(row=0,column=0,sticky="nsew")
        tk.Label(mid,text="VS",bg=BG,fg=TEXT3,font=F(18,"bold"),
                 width=S(4)).grid(row=0,column=2,padx=S(8))
        self.rp=tk.Frame(mid,bg=CARD_BG,highlightbackground=ACCENT3,highlightthickness=S(2))
        self.rp.grid(row=0,column=4,sticky="nsew")

        # buttons
        bf=tk.Frame(self,bg=BG,pady=S(14)); bf.pack(fill="x",padx=S(16))
        bf.columnconfigure(0,weight=1); bf.columnconfigure(1,weight=1); bf.columnconfigure(2,weight=1)

        self._mkbtn(bf,"✅   Same Person  —  Merge",MERGE_Y,"white",0,self._yes)
        self._mkbtn(bf,"❌   Different People",MERGE_N,"white",1,self._no)
        tk.Button(bf,text="⏭   Skip This Pair",
                  bg=BORDER,fg=TEXT2,font=F(12,"bold"),relief="flat",bd=0,
                  cursor="hand2",pady=S(14),activebackground=BORDER2,
                  command=self._skip).grid(row=0,column=2,sticky="ew",padx=(S(6),0))

        self.bind("y",lambda e:self._yes()); self.bind("Y",lambda e:self._yes())
        self.bind("n",lambda e:self._no());  self.bind("N",lambda e:self._no())
        self.bind("s",lambda e:self._skip())
        self.bind("<Return>",lambda e:self._yes())
        self.bind("<Escape>",lambda e:self._no())

    def _mkbtn(self,p,txt,bg,fg,col,cmd):
        pad=(0,S(6)) if col==0 else (S(6),S(6)) if col==1 else (S(6),0)
        tk.Button(p,text=txt,bg=bg,fg=fg,font=F(12,"bold"),relief="flat",bd=0,
                  cursor="hand2",pady=S(14),activebackground=bg,
                  command=cmd).grid(row=0,column=col,sticky="ew",
                  padx=pad)

    def _resolve(self,t):
        while self.merge_map.get(t,t)!=t: t=self.merge_map[t]
        return t

    def _show(self):
        while self.pair_idx<len(self.pairs):
            a,b=self.pairs[self.pair_idx]
            if self._resolve(a)!=self._resolve(b): break
            self.pair_idx+=1
        if self.pair_idx>=len(self.pairs): self._finish(); return
        a,b=self.pairs[self.pair_idx]
        rem=sum(1 for pa,pb in self.pairs[self.pair_idx:]
                if self._resolve(pa)!=self._resolve(pb))
        self.lbl_prog.config(
            text=f"Pair {self.pair_idx+1} of {len(self.pairs)}   ({rem} remaining)")
        self._refs.clear()
        self._fill(self.lp,self._resolve(a),ACCENT)
        self._fill(self.rp,self._resolve(b),ACCENT3)

    def _fill(self,panel,tag,col):
        for w in panel.winfo_children(): w.destroy()
        img_set=self.lti.get(tag,set()); n=len(img_set)
        hdr=tk.Frame(panel,bg=col); hdr.pack(fill="x")
        tk.Label(hdr,text=f"  {tag}",bg=col,fg="white",
                 font=F(11,"bold"),pady=S(10)).pack(side="left")
        tk.Label(hdr,text=f"{n} photo{'s' if n!=1 else ''}",
                 bg=col,fg="white",font=F(10),
                 padx=S(10)).pack(side="right")
        g=tk.Frame(panel,bg=CARD_BG); g.pack(fill="both",expand=True,padx=S(10),pady=S(10))
        shown=0
        for i,ip in enumerate(self.image_paths):
            if shown>=6: break
            if ip not in img_set: continue
            bgr=self.previews[i]; bh,bw=bgr.shape[:2]
            side=max(bh,bw); sq=np.zeros((side,side,3),np.uint8)
            sq[(side-bh)//2:(side-bh)//2+bh,(side-bw)//2:(side-bw)//2+bw]=bgr
            sz=S(120)
            pil=Image.fromarray(cv2.cvtColor(sq,cv2.COLOR_BGR2RGB)).resize((sz,sz),Image.LANCZOS)
            tki=ImageTk.PhotoImage(pil); self._refs.append(tki)
            r2,c2=shown//3,shown%3
            cell=tk.Frame(g,bg=CARD_BG); cell.grid(row=r2,column=c2,padx=S(4),pady=S(4))
            lbl=tk.Label(cell,image=tki,bg=CARD_BG,
                         highlightbackground=col,highlightthickness=S(2))
            lbl.pack(); shown+=1
        if n>6:
            tk.Label(panel,text=f"+ {n-6} more photos",
                     bg=CARD_BG,fg=TEXT3,font=F(9)).pack(pady=S(4))

    def _yes(self):
        a,b=self.pairs[self.pair_idx]
        ca,cb=self._resolve(a),self._resolve(b)
        if ca==cb: self.pair_idx+=1; self._show(); return
        src=self.ltf.get(cb); dst=self.ltf.get(ca)
        if src and src.exists() and dst and dst.exists():
            for f in src.iterdir():
                d2=dst/f.name
                if not d2.exists(): shutil.move(str(f),str(d2))
            try: src.rmdir()
            except: pass
        self.merge_map[cb]=ca
        for p in self.lti.get(cb,set()): self.lti.setdefault(ca,set()).add(p)
        self.lti.pop(cb,None); self.ltf.pop(cb,None)
        self.pair_idx+=1; self._show()

    def _no(self):   self.pair_idx+=1; self._show()
    def _skip(self): self.pair_idx+=1; self._show()
    def _finish(self): self.grab_release(); self.destroy()

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ══════════════════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Sorter  ·  ArcFace AI  ·  Fully Local")
        self.configure(bg=BG)
        self.tk.call("tk", "scaling", SCALE)
        sw,sh=self.winfo_screenwidth(),self.winfo_screenheight()
        W=min(S(1680),sw-S(40)); H=min(S(1000),sh-S(60))
        self.geometry(f"{W}x{H}+{(sw-W)//2}+{(sh-H)//2}")
        self.minsize(S(1100),S(700))

        self.v_in   = tk.StringVar()
        self.v_out  = tk.StringVar()
        self.v_thr  = tk.DoubleVar(value=0.40)
        self.v_vthr = tk.DoubleVar(value=0.35)
        self.v_stat = tk.StringVar(value="Select an input folder, then click  ▶ Start Sorting")

        self.q=queue.Queue()
        self.image_paths=[]; self.previews=[]; self.labels=[]
        self.mode_tags=[]; self.label_to_images={}
        self.label_to_folder={}; self.label_to_mode={}
        self.out_root=None; self.rename_vars={}; self._refs=[]

        self._ttk_style()
        self._build_ui()
        self._poll()

    # ── ttk ───────────────────────────────────────────────────────────────────
    def _ttk_style(self):
        s=ttk.Style(self); s.theme_use("clam")
        s.configure("Vertical.TScrollbar",
                    background=BORDER,troughcolor=BG,
                    arrowcolor=TEXT3,borderwidth=0,relief="flat",
                    gripcount=0)
        s.map("Vertical.TScrollbar",background=[("active",BORDER2)])

    # ── main layout ───────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── top header bar ────────────────────────────────────────────────────
        hdr=tk.Frame(self,bg=HEADER_BG)
        hdr.pack(fill="x")

        icon_lbl=tk.Label(hdr,text="🧠",bg=HEADER_BG,font=F(20),
                          padx=S(18),pady=S(14))
        icon_lbl.pack(side="left")
        tk.Label(hdr,text="Face Sorter",bg=HEADER_BG,fg="white",
                 font=F(18,"bold")).pack(side="left")
        tk.Label(hdr,text=" · ArcFace AI · Fully Local",
                 bg=HEADER_BG,fg="#9090C0",font=F(12)).pack(side="left")

        # step pills
        pill_frame=tk.Frame(hdr,bg=HEADER_BG)
        pill_frame.pack(side="right",padx=S(20))
        for i,txt in enumerate(["1  Scan","2  Cluster","3  Merge","4  Name"]):
            c=ACCENT if i==0 else "#2E2E4E"
            tk.Label(pill_frame,text=txt,bg=c,fg="white",
                     font=F(9,"bold"),padx=S(12),pady=S(5),
                     relief="flat").pack(side="left",padx=S(3),pady=S(8))

        # ── body ──────────────────────────────────────────────────────────────
        body=tk.Frame(self,bg=BG); body.pack(fill="both",expand=True)
        body.columnconfigure(1,weight=1); body.rowconfigure(0,weight=1)

        # left sidebar (fixed width)
        self.sidebar=tk.Frame(body,bg=SIDEBAR_BG,width=S(440))
        self.sidebar.grid(row=0,column=0,sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.columnconfigure(0,weight=1)

        # right content
        self.content=tk.Frame(body,bg=BG)
        self.content.grid(row=0,column=1,sticky="nsew")

        # sidebar separator
        tk.Frame(body,bg=BORDER,width=S(1)).grid(row=0,column=0,
                 sticky="nse",pady=0)

        self._build_sidebar()
        self._build_content()

        # ── status bar ────────────────────────────────────────────────────────
        sb=tk.Frame(self,bg=SIDEBAR_BG,pady=S(8))
        sb.pack(fill="x",side="bottom")
        tk.Frame(sb,bg=BORDER,height=S(1)).pack(fill="x",side="top")
        tk.Label(sb,textvariable=self.v_stat,bg=SIDEBAR_BG,fg=TEXT2,
                 font=F(9),anchor="w",padx=S(20)).pack(side="left",fill="x")

    # ── sidebar ───────────────────────────────────────────────────────────────
    def _build_sidebar(self):
        p=self.sidebar
        # make sidebar scrollable to avoid any clipping
        canvas=tk.Canvas(p,bg=SIDEBAR_BG,highlightthickness=0,bd=0)
        vsb=ttk.Scrollbar(p,orient="vertical",command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right",fill="y")
        canvas.pack(side="left",fill="both",expand=True)
        inner=tk.Frame(canvas,bg=SIDEBAR_BG)
        cw=canvas.create_window((0,0),window=inner,anchor="nw")
        inner.bind("<Configure>",lambda e:(
            canvas.configure(scrollregion=canvas.bbox("all"))))
        canvas.bind("<Configure>",lambda e:canvas.itemconfig(cw,width=e.width))
        canvas.bind_all("<MouseWheel>",lambda e:
            canvas.yview_scroll(int(-1*(e.delta/120)),"units"))
        inner.columnconfigure(0,weight=1)

        row=0

        # ── section: Folders ──────────────────────────────────────────────────
        self._section_hdr(inner,"📁  Folders",row); row+=1

        self._folder_row(inner,"Input folder:",  self.v_in,  self._pick_in,  row); row+=1
        self._folder_row(inner,"Output folder:", self.v_out, self._pick_out, row); row+=1
        tk.Label(inner,
                 text="Leave Output blank → _sorted folder created inside Input",
                 bg=SIDEBAR_BG,fg=TEXT3,font=F(8),
                 padx=S(20),pady=S(2),anchor="w",
                 wraplength=S(390)).grid(row=row,column=0,sticky="ew"); row+=1

        self._divider(inner,row); row+=1

        # ── section: AI Model ─────────────────────────────────────────────────
        self._section_hdr(inner,"🧠  AI Model",row); row+=1

        model_card=tk.Frame(inner,bg=PANEL_STRIPE,
                            highlightbackground=BORDER,highlightthickness=S(1))
        model_card.grid(row=row,column=0,sticky="ew",padx=S(16),pady=S(6)); row+=1
        model_card.columnconfigure(0,weight=1)
        info=[
            ("ArcFace  buffalo_l","ResNet-50 · 600 K identities"),
            ("512-dim embedding","Cosine similarity matching"),
            ("~99.7% LFW accuracy","Industry-grade accuracy"),
            ("First run","Downloads model ~200 MB once"),
        ]
        for k,v in info:
            r2=tk.Frame(model_card,bg=PANEL_STRIPE)
            r2.pack(fill="x",padx=S(14),pady=S(3))
            tk.Label(r2,text=k,bg=PANEL_STRIPE,fg=ACCENT,
                     font=F(9,"bold"),width=20,anchor="w").pack(side="left")
            tk.Label(r2,text=v,bg=PANEL_STRIPE,fg=TEXT2,
                     font=F(9),anchor="w").pack(side="left",padx=(S(4),0))
        tk.Frame(model_card,bg=PANEL_STRIPE,height=S(6)).pack()

        self._divider(inner,row); row+=1

        # ── section: Thresholds ───────────────────────────────────────────────
        self._section_hdr(inner,"⚙️  Clustering Threshold",row); row+=1

        self._slider_block(inner,
                           "👤  Face threshold",self.v_thr,0.20,0.65,
                           "0.20 = very strict   ·   0.65 = very lenient\n"
                           "Recommended 0.35–0.45  (same person ≈ < 0.30)",
                           row); row+=1

        self._slider_block(inner,
                           "🖼  Visual threshold",self.v_vthr,0.15,0.60,
                           "Applied to photos where no face was detected",
                           row); row+=1

        self._divider(inner,row); row+=1

        # ── START BUTTON (always visible, big) ────────────────────────────────
        btn_frame=tk.Frame(inner,bg=SIDEBAR_BG)
        btn_frame.grid(row=row,column=0,sticky="ew",
                       padx=S(16),pady=(S(10),S(6))); row+=1
        btn_frame.columnconfigure(0,weight=1)
        self.run_btn=tk.Button(btn_frame,
                               text="▶   Start Sorting",
                               bg=ACCENT,fg="white",
                               font=F(14,"bold"),
                               relief="flat",bd=0,cursor="hand2",
                               activebackground=ACCENT_HVR,
                               activeforeground="white",
                               pady=S(16),
                               command=self._start)
        self.run_btn.grid(row=0,column=0,sticky="ew")

        self._divider(inner,row); row+=1

        # ── section: Log ──────────────────────────────────────────────────────
        self._section_hdr(inner,"📋  Log",row); row+=1

        log_frame=tk.Frame(inner,bg=SIDEBAR_BG,
                           highlightbackground=BORDER,highlightthickness=S(1))
        log_frame.grid(row=row,column=0,sticky="ew",
                       padx=S(16),pady=(0,S(16))); row+=1
        self.log=tk.Text(log_frame,bg="#FAFAFA",fg=TEXT,font=F(9),
                         relief="flat",bd=0,state="disabled",
                         wrap="word",height=12,
                         padx=S(10),pady=S(8))
        lsb=ttk.Scrollbar(log_frame,command=self.log.yview)
        self.log.configure(yscrollcommand=lsb.set)
        lsb.pack(side="right",fill="y"); self.log.pack(fill="both",expand=True)
        for tag,col,bold in [
            ("ok",OK,False),("vis",ACCENT3,False),("warn",WARN,False),
            ("err",ERR,False),("head",ACCENT,True),("merge",MERGE_Y,True)]:
            self.log.tag_config(tag,foreground=col,
                                font=F(10,"bold") if bold else F(9))

    # ── content area ──────────────────────────────────────────────────────────
    def _build_content(self):
        p=self.content; p.columnconfigure(0,weight=1); p.rowconfigure(1,weight=1)

        # top bar
        top=tk.Frame(p,bg=BG); top.grid(row=0,column=0,sticky="ew",
                                        padx=S(20),pady=(S(16),S(8)))
        top.columnconfigure(0,weight=1)
        tk.Label(top,text="Clusters — Review & Name",
                 bg=BG,fg=TEXT,font=F(16,"bold")).pack(side="left")

        legend=tk.Frame(top,bg=BG); legend.pack(side="left",padx=S(24))
        for col2,txt in [(ACCENT,"👤 Person_N = face"),(ACCENT3,"🖼 Group_N = visual")]:
            tk.Label(legend,text=txt,bg=BG,fg=col2,font=F(10)).pack(side="left",padx=S(10))

        self.save_all_btn=tk.Button(top,
                                   text="💾  Save All Names",
                                   bg=OK,fg="white",font=F(11,"bold"),
                                   relief="flat",bd=0,cursor="hand2",
                                   activebackground="#166a3c",
                                   activeforeground="white",
                                   padx=S(20),pady=S(10),
                                   state="disabled",command=self._save_all)
        self.save_all_btn.pack(side="right")

        tk.Frame(p,bg=BORDER,height=S(1)).grid(row=0,column=0,
                 sticky="sew",padx=S(20),pady=(S(52),0))

        # scrollable cluster grid
        wrap=tk.Frame(p,bg=BG); wrap.grid(row=1,column=0,sticky="nsew",
                                          padx=S(10),pady=S(8))
        wrap.columnconfigure(0,weight=1); wrap.rowconfigure(0,weight=1)
        self.canvas=tk.Canvas(wrap,bg=BG,highlightthickness=0)
        vsb=ttk.Scrollbar(wrap,orient="vertical",command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.grid(row=0,column=1,sticky="ns")
        self.canvas.grid(row=0,column=0,sticky="nsew")
        self.cf=tk.Frame(self.canvas,bg=BG)
        self._cw=self.canvas.create_window((0,0),window=self.cf,anchor="nw")
        self.cf.bind("<Configure>",lambda e:self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",lambda e:self.canvas.itemconfig(
            self._cw,width=e.width))

        # placeholder
        self.placeholder=tk.Label(self.cf,
            text="Results will appear here after sorting.\n\n"
                 "Select a folder on the left and click  ▶ Start Sorting",
            bg=BG,fg=TEXT3,font=F(13),justify="center",pady=S(80))
        self.placeholder.pack(expand=True)

    # ── sidebar helpers ───────────────────────────────────────────────────────
    def _section_hdr(self,p,title,row):
        f=tk.Frame(p,bg=SIDEBAR_BG)
        f.grid(row=row,column=0,sticky="ew",padx=S(16),pady=(S(14),S(4)))
        tk.Label(f,text=title,bg=SIDEBAR_BG,fg=ACCENT,
                 font=F(11,"bold")).pack(side="left")

    def _divider(self,p,row):
        tk.Frame(p,bg=BORDER,height=S(1)).grid(
            row=row,column=0,sticky="ew",padx=S(16),pady=S(4))

    def _folder_row(self,parent,label,var,cmd,row):
        f=tk.Frame(parent,bg=SIDEBAR_BG)
        f.grid(row=row,column=0,sticky="ew",padx=S(16),pady=S(5))
        f.columnconfigure(1,weight=1)
        tk.Label(f,text=label,bg=SIDEBAR_BG,fg=TEXT2,font=F(10),
                 width=14,anchor="w").grid(row=0,column=0,sticky="w")
        e=tk.Entry(f,textvariable=var,bg=BG,fg=TEXT,
                   insertbackground=ACCENT,relief="flat",bd=0,font=F(10),
                   highlightthickness=S(1),highlightbackground=BORDER,
                   highlightcolor=ACCENT)
        e.grid(row=0,column=1,sticky="ew",padx=(S(6),S(6)),ipady=S(7))
        tk.Button(f,text="Browse",bg=ACCENT,fg="white",font=F(9,"bold"),
                  relief="flat",bd=0,cursor="hand2",
                  activebackground=ACCENT_HVR,activeforeground="white",
                  padx=S(12),pady=S(7),command=cmd).grid(row=0,column=2)

    def _slider_block(self,parent,label,var,mn,mx,hint,row):
        f=tk.Frame(parent,bg=SIDEBAR_BG)
        f.grid(row=row,column=0,sticky="ew",padx=S(16),pady=S(5))
        f.columnconfigure(1,weight=1)
        tk.Label(f,text=label,bg=SIDEBAR_BG,fg=TEXT,font=F(10),
                 anchor="w").grid(row=0,column=0,sticky="w")
        val_lbl=tk.Label(f,bg=PANEL_STRIPE,fg=ACCENT,font=F(10,"bold"),
                         width=5,anchor="center",
                         highlightbackground=BORDER,highlightthickness=S(1))
        val_lbl.grid(row=0,column=2,padx=(S(8),0),ipady=S(4))
        def _u(*_): val_lbl.config(text=f"{var.get():.2f}")
        var.trace_add("write",_u); _u()
        sl=tk.Scale(f,from_=mn,to=mx,resolution=0.01,variable=var,
                    orient="horizontal",bg=SIDEBAR_BG,fg=TEXT2,
                    troughcolor=BORDER,highlightthickness=0,
                    activebackground=ACCENT,showvalue=False,
                    length=S(200))
        sl.grid(row=0,column=1,sticky="ew",padx=(S(8),0))
        tk.Label(parent,text=hint,bg=SIDEBAR_BG,fg=TEXT3,font=F(8),
                 padx=S(16),anchor="w",justify="left",
                 wraplength=S(390)).grid(row=row+1 if False else row,
                 column=0,sticky="ew")
        # hint on next row — re-assign row properly by putting it here
        hint_lbl=tk.Label(parent,text=hint,bg=SIDEBAR_BG,fg=TEXT3,
                          font=F(8),padx=S(20),anchor="w",
                          justify="left",wraplength=S(380))
        hint_lbl.grid(row=row,column=0,sticky="ew")
        # put slider block above hint — we need to reorder
        f.grid(row=row,column=0,sticky="ew",padx=S(16),pady=(S(5),0))
        hint_lbl.grid_forget()
        # correct approach: single container
        outer=tk.Frame(parent,bg=SIDEBAR_BG)
        outer.grid(row=row,column=0,sticky="ew",padx=S(16),pady=S(4))
        outer.columnconfigure(1,weight=1)
        f.grid_forget(); hint_lbl.grid_forget()
        tk.Label(outer,text=label,bg=SIDEBAR_BG,fg=TEXT,
                 font=F(10,"bold"),anchor="w").grid(
                 row=0,column=0,columnspan=3,sticky="w",pady=(S(2),0))
        sl2=tk.Scale(outer,from_=mn,to=mx,resolution=0.01,variable=var,
                     orient="horizontal",bg=SIDEBAR_BG,fg=TEXT2,
                     troughcolor=BORDER,highlightthickness=0,
                     activebackground=ACCENT,showvalue=False,
                     length=S(220))
        sl2.grid(row=1,column=0,columnspan=2,sticky="ew")
        val2=tk.Label(outer,bg=PANEL_STRIPE,fg=ACCENT,font=F(11,"bold"),
                      width=6,anchor="center",
                      highlightbackground=BORDER,highlightthickness=S(1))
        val2.grid(row=1,column=2,padx=(S(8),0),ipady=S(5))
        def _u2(*_): val2.config(text=f"{var.get():.2f}")
        var.trace_add("write",_u2); _u2()
        tk.Label(outer,text=hint,bg=SIDEBAR_BG,fg=TEXT3,font=F(8),
                 anchor="w",justify="left",
                 wraplength=S(390)).grid(
                 row=2,column=0,columnspan=3,sticky="ew",pady=(S(2),S(4)))

    # ── logging ───────────────────────────────────────────────────────────────
    def _log(self,msg,tag=None):
        self.log.configure(state="normal")
        self.log.insert("end",msg+"\n",tag or "")
        self.log.see("end")
        self.log.configure(state="disabled")

    # ── queue ─────────────────────────────────────────────────────────────────
    def _poll(self):
        try:
            while True:
                m=self.q.get_nowait(); k=m["kind"]
                if   k=="log":  self._log(m["t"],m.get("tag"))
                elif k=="stat": self.v_stat.set(m["t"])
                elif k=="done": self._on_done(m)
                elif k=="err":
                    self._log("✗  "+m["t"],"err")
                    self.v_stat.set("Error — see log.")
                    self.run_btn.config(state="normal",text="▶   Start Sorting")
        except queue.Empty: pass
        self.after(80,self._poll)

    def _pick_in(self):
        d=filedialog.askdirectory(title="Select photo folder")
        if d: self.v_in.set(d)
    def _pick_out(self):
        d=filedialog.askdirectory(title="Select output folder")
        if d: self.v_out.set(d)

    # ── start ─────────────────────────────────────────────────────────────────
    def _start(self):
        folder=self.v_in.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showerror("No folder","Please select a valid input folder first.")
            return
        self.run_btn.config(state="disabled",text="⏳  Working…")
        self.log.configure(state="normal"); self.log.delete("1.0","end")
        self.log.configure(state="disabled")
        if hasattr(self,"placeholder"): self.placeholder.pack_forget()
        for w in self.cf.winfo_children(): w.destroy()
        self.rename_vars.clear(); self._refs.clear()
        self.cf.__dict__.pop("_cards",None)
        self.save_all_btn.config(state="disabled")
        threading.Thread(
            target=self._worker,
            args=(folder,self.v_thr.get(),self.v_vthr.get(),
                  self.v_out.get().strip() or None),
            daemon=True).start()

    # ── worker ────────────────────────────────────────────────────────────────
    def _worker(self, folder, thr, vthr, out_override):
        q=self.q
        log  = lambda t,tag=None: q.put({"kind":"log","t":t,"tag":tag})
        stat = lambda t:          q.put({"kind":"stat","t":t})
        try:
            if not ensure_model(log):
                raise RuntimeError("Could not load ArcFace model. Check internet for first run.")
            log("🧠  Loading ArcFace model…","head"); stat("Loading ArcFace…")
            embedder=ArcFaceEmbedder()
            log("   ✓ ArcFace buffalo_l loaded (RetinaFace + ResNet-50)","ok")

            files=sorted(p for p in Path(folder).iterdir()
                         if p.suffix.lower() in IMAGE_EXTS)
            if not files: raise RuntimeError(f"No images found in '{folder}'.")
            log(f"▶  {len(files)} images found","head")

            fp,fe,fp2=[],[],[]
            vp,vv,vp2=[],[],[]

            for idx,p in enumerate(files):
                stat(f"[{idx+1}/{len(files)}]  {p.name}")
                img=load_image(str(p))
                if img is None:
                    log(f"  skip  {p.name}","warn"); continue
                boxes=embedder.detect(img)
                if boxes:
                    for box in boxes:
                        emb=embedder.embed(img,box)
                        if emb is None: continue
                        x1,y1,x2,y2=box
                        H2,W2=img.shape[:2]
                        crop=img[max(0,y1):min(H2,y2),max(0,x1):min(W2,x2)]
                        prev=cv2.resize(crop,(120,120)) if crop.size>0 else np.zeros((120,120,3),np.uint8)
                        fp.append(str(p)); fe.append(emb); fp2.append(prev)
                    log(f"  👤 {len(boxes)} face(s)  {p.name}","ok")
                else:
                    feat=visual_feature(img)
                    th2,tw2=img.shape[:2]; sc=120/max(th2,tw2)
                    prev=cv2.resize(img,(max(1,int(tw2*sc)),max(1,int(th2*sc))))
                    vp.append(str(p)); vv.append(feat); vp2.append(prev)
                    log(f"  🖼 visual  {p.name}","vis")

            log("","")
            log(f"✓  {len(fp)} face embeddings  ·  {len(vp)} visual fallbacks","ok")

            fl,vl=[],[]
            if fe:
                log(f"Clustering {len(fp)} faces  (threshold={thr:.2f})…","head")
                stat("Clustering faces…")
                fl=agglomerative_cluster(fe,thr)
                n=len(set(l for l in fl if l!=-1))
                log(f"   ✓ {n} person cluster(s)","ok")
            if vv:
                log(f"Clustering {len(vp)} visuals…","head")
                stat("Clustering visuals…")
                vl=agglomerative_cluster(vv,vthr)
                mf=max((l for l in fl if l!=-1),default=-1)
                vl=[l if l==-1 else l+mf+1 for l in vl]
                log(f"   ✓ {len(set(l for l in vl if l!=-1))} visual group(s)","ok")

            all_paths=fp+vp; all_labels=fl+vl
            all_prevs=fp2+vp2; all_modes=["face"]*len(fp)+["visual"]*len(vp)
            if not all_paths: raise RuntimeError("No images could be processed.")

            log("Copying to output folders…","head"); stat("Copying…")
            base=out_override or folder
            lti,ltf,ltm,out_root=build_output(base,all_paths,all_labels,all_modes)
            log(f"   ✓ Output: {out_root}","ok")
            for tag in sorted(lti):
                icon="👤" if ltm.get(tag)=="face" else "🖼"
                log(f"   {icon}  {tag:28s}  {len(lti[tag])} photo(s)")

            face_tags=[t for t in lti if ltm.get(t)=="face" and t!="Unmatched"]
            log("","")
            if len(face_tags)>=2:
                log(f"Opening merge review for {len(face_tags)} face clusters…","merge")
            q.put({"kind":"done",
                   "paths":all_paths,"prevs":all_prevs,
                   "labels":all_labels,"modes":all_modes,
                   "lti":lti,"ltf":ltf,"ltm":ltm,
                   "out_root":out_root,"face_tags":face_tags})
        except Exception as e:
            import traceback; traceback.print_exc()
            q.put({"kind":"err","t":str(e)})

    # ── on done ───────────────────────────────────────────────────────────────
    def _on_done(self,m):
        self.image_paths=m["paths"]; self.previews=m["prevs"]
        self.labels=m["labels"]; self.mode_tags=m["modes"]
        self.label_to_images=m["lti"]; self.label_to_folder=m["ltf"]
        self.label_to_mode=m["ltm"]; self.out_root=m["out_root"]
        self.run_btn.config(state="normal",text="▶   Start Sorting")
        face_tags=m.get("face_tags",[])
        if len(face_tags)>=2:
            self.v_stat.set(f"Clustering done — opening merge review for {len(face_tags)} clusters…")
            self.after(200,lambda:self._open_merge(face_tags))
        else:
            self.v_stat.set("Done! Type names and click Save All Names.")
            self._build_cards(); self.save_all_btn.config(state="normal")

    def _open_merge(self,face_tags):
        dlg=MergeDialog(self,face_tags,self.label_to_images,
                        self.label_to_folder,self.image_paths,self.previews)
        self.wait_window(dlg)
        self.label_to_images=dlg.lti; self.label_to_folder=dlg.ltf
        merged=sum(1 for t,c in dlg.merge_map.items() if c!=t)
        self._log(f"✓  {merged} cluster(s) merged." if merged else "No merges.","merge")
        self.v_stat.set("Review done! Type names and click Save All Names.")
        self._build_cards(); self.save_all_btn.config(state="normal")

    # ── cluster cards ─────────────────────────────────────────────────────────
    def _build_cards(self):
        for w in self.cf.winfo_children(): w.destroy()
        self.rename_vars.clear(); self._refs.clear()
        self.cf.__dict__.pop("_cards",None)
        tags=sorted(self.label_to_folder,key=lambda t:(t=="Unmatched",t))
        # 2-column grid
        self.cf.columnconfigure(0,weight=1); self.cf.columnconfigure(1,weight=1)
        for i,tag in enumerate(tags):
            self._card_cluster(tag,i//2,i%2)

    def _card_cluster(self,tag,grid_row,grid_col):
        mode=self.label_to_mode.get(tag,"face"); is_face=(mode=="face")
        col=ACCENT if is_face else ACCENT3
        badge="👤  ArcFace" if is_face else "🖼  Visual"

        outer=tk.Frame(self.cf,bg=BG)
        outer.grid(row=grid_row,column=grid_col,sticky="nsew",
                   padx=S(8),pady=S(8))
        outer.columnconfigure(0,weight=1)

        card=tk.Frame(outer,bg=CARD_BG,
                      highlightbackground=BORDER2,highlightthickness=S(1))
        card.pack(fill="both",expand=True)

        # coloured top bar
        top=tk.Frame(card,bg=col,pady=S(1)); top.pack(fill="x")

        hdr=tk.Frame(card,bg=CARD_BG); hdr.pack(fill="x",padx=S(12),pady=(S(8),S(4)))
        n=len(self.label_to_images.get(tag,set()))
        tk.Label(hdr,text=tag,bg=CARD_BG,fg=col,
                 font=F(12,"bold")).pack(side="left")
        tk.Label(hdr,text=f"  {n} photo{'s' if n!=1 else ''}",
                 bg=CARD_BG,fg=TEXT3,font=F(10)).pack(side="left")
        tk.Label(hdr,text=badge,bg=PANEL_STRIPE,fg=col,
                 font=F(8,"bold"),padx=S(8),pady=S(3),
                 relief="flat").pack(side="right")

        # thumbnails
        trow=tk.Frame(card,bg=CARD_BG); trow.pack(fill="x",padx=S(10),pady=S(6))
        img_set=self.label_to_images.get(tag,set()); shown=0
        for i,ip in enumerate(self.image_paths):
            if shown>=8: break
            if ip not in img_set: continue
            bgr=self.previews[i]; bh,bw=bgr.shape[:2]
            side=max(bh,bw); sq=np.zeros((side,side,3),np.uint8)
            sq[(side-bh)//2:(side-bh)//2+bh,(side-bw)//2:(side-bw)//2+bw]=bgr
            sz=S(76)
            pil=Image.fromarray(cv2.cvtColor(sq,cv2.COLOR_BGR2RGB)).resize((sz,sz),Image.LANCZOS)
            tki=ImageTk.PhotoImage(pil); self._refs.append(tki)
            lbl=tk.Label(trow,image=tki,bg=CARD_BG,
                         highlightbackground=BORDER2,highlightthickness=S(1),
                         cursor="hand2")
            lbl.pack(side="left",padx=S(2)); shown+=1
        if len(img_set)>shown:
            tk.Label(trow,text=f"+{len(img_set)-shown}",
                     bg=PANEL_STRIPE,fg=TEXT2,font=F(9,"bold"),
                     padx=S(8),pady=S(4)).pack(side="left",padx=S(4))

        # separator
        tk.Frame(card,bg=BORDER,height=S(1)).pack(fill="x",padx=S(10))

        # name row
        ren=tk.Frame(card,bg=CARD_BG); ren.pack(fill="x",padx=S(10),pady=S(10))
        ren.columnconfigure(1,weight=1)
        tk.Label(ren,text="Name:",bg=CARD_BG,fg=TEXT2,
                 font=F(10)).grid(row=0,column=0,sticky="w",padx=(0,S(8)))
        var=tk.StringVar(); self.rename_vars[tag]=var
        e=tk.Entry(ren,textvariable=var,bg=BG,fg=TEXT,
                   insertbackground=ACCENT,relief="flat",bd=0,font=F(11),
                   highlightthickness=S(1),highlightbackground=BORDER,
                   highlightcolor=col)
        e.grid(row=0,column=1,sticky="ew",ipady=S(7))
        e.bind("<Return>",lambda ev,t=tag:self._save1(t))

        save_btn=tk.Button(ren,text="Save",bg=col,fg="white",
                           font=F(10,"bold"),relief="flat",bd=0,
                           cursor="hand2",padx=S(16),pady=S(7),
                           activebackground=ACCENT_HVR,
                           command=lambda t=tag:self._save1(t))
        save_btn.grid(row=0,column=2,padx=(S(8),0))

        slbl=tk.Label(ren,text="",bg=CARD_BG,fg=OK,font=F(9))
        slbl.grid(row=1,column=0,columnspan=3,sticky="w",pady=(S(4),0))
        self.cf.__dict__.setdefault("_cards",{})[tag]=(card,slbl)

    # ── save ──────────────────────────────────────────────────────────────────
    def _safe(self,raw):
        return "".join(c for c in raw if c.isalnum() or c in " _-").strip().replace(" ","_")

    def _save1(self,tag):
        name=self.rename_vars[tag].get().strip()
        if not name: messagebox.showwarning("Empty","Type a name first."); return
        safe=self._safe(name)
        if not safe: messagebox.showerror("Invalid","No valid characters."); return
        old=self.label_to_folder[tag]; new=old.parent/safe
        if new.exists() and new!=old:
            messagebox.showerror("Already exists",f"A folder named '{safe}' already exists.")
            return
        try: old.rename(new); self.label_to_folder[tag]=new
        except Exception as ex: messagebox.showerror("Error",str(ex)); return
        cards=self.cf.__dict__.get("_cards",{})
        if tag in cards: cards[tag][1].config(text=f"✓  Saved as  '{safe}'")
        self._log(f"  '{tag}'  →  '{safe}'","ok")
        self.v_stat.set(f"Saved '{tag}' → '{safe}'")

    def _save_all(self):
        saved=skipped=0
        for tag,var in self.rename_vars.items():
            safe=self._safe(var.get())
            if not safe: skipped+=1; continue
            old=self.label_to_folder[tag]; new=old.parent/safe
            if new.exists() and new!=old: skipped+=1; continue
            try: old.rename(new); self.label_to_folder[tag]=new; saved+=1
            except: skipped+=1
        self._log(f"💾  {saved} renamed, {skipped} skipped.","ok")
        self.v_stat.set(f"Done — {saved} renamed, {skipped} skipped.")
        messagebox.showinfo("Complete",
            f"✅  {saved} folder(s) renamed successfully.\n\n📁  {self.out_root}")

if __name__=="__main__":
    App().mainloop()