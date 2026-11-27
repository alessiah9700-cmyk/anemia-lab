import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import cv2
import threading

st.set_page_config(page_title="Anemia Lab", page_icon="🔬", layout="centered")
st.title("Anemia Lab")
st.caption("Prototipo sperimentale • ricerca")
st.warning("Non è un dispositivo medico. Non misura emoglobina e non permette di confermare o escludere anemia. Usare soltanto immagini di test autorizzate e non identificabili.")
REPO="dawahealth/anemia_screeniing"

@st.cache_resource
def load_model():
    import torch
    import timm
    from torch import nn
    from huggingface_hub import hf_hub_download
    mean,std=[np.load(hf_hub_download(REPO,n),allow_pickle=False) for n in ("ref_mean.npy","ref_std.npy")]
    backbone=timm.create_model("vit_small_patch14_dinov2.lvd142m",pretrained=True,num_classes=0,img_size=224).eval()
    layers=[]
    for a,b,p in [(384,512,.5),(512,256,.4)]:
        layers.extend([nn.Linear(a,b),nn.BatchNorm1d(b),nn.ReLU(),nn.Dropout(p)])
    head=nn.Sequential(*layers,nn.Linear(256,4))
    head.load_state_dict(torch.load(hf_hub_download(REPO,"dinov2_classifier_best.pt"),map_location="cpu",weights_only=True),strict=True)
    return backbone,head.eval(),mean,std,threading.Lock()

def prepare(rgb,mean,std):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    highlights=np.uint8(hsv[:,:,2]>240)*255
    highlights=cv2.dilate(highlights,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    rgb=cv2.inpaint(rgb,highlights,3,cv2.INPAINT_TELEA)
    v=rgb.astype(np.float32)
    flat=v.reshape(-1,3)
    adjusted=(v-flat.mean(0))/(flat.std(0)+1e-6)*std.reshape(3)+mean.reshape(3)
    return cv2.resize(np.clip(.7*v+.3*adjusted,0,255).astype(np.uint8),(224,224))

consent=st.checkbox("Comprendo i limiti e autorizzo l'elaborazione server della sola immagine di test, non identificabile.")
if consent:
    photo=st.file_uploader("Carica una foto di test già ritagliata sulla congiuntiva",type=["jpg","jpeg","png"])
    if photo and st.button("Esegui analisi sperimentale",type="primary"):
        try:
            img=ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
            img.thumbnail((1600,1600))
            rgb=np.asarray(img)
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            if min(gray.shape)<100 or gray.mean()<25 or gray.mean()>235 or cv2.Laplacian(gray,cv2.CV_64F).var()<12:
                st.error("Qualità insufficiente. Nessuna inferenza eseguita.")
            else:
                import torch
                with st.spinner("Caricamento del modello e analisi..."):
                    backbone,head,mean,std,lock=load_model()
                    processed=prepare(rgb,mean,std)
                    # Experimental preprocessing: not verified against the authors' pipeline.
                    tensor=torch.from_numpy(processed.copy()).permute(2,0,1).float()/255
                    with lock,torch.inference_mode():
                        scores=torch.softmax(head(backbone(tensor.unsqueeze(0))),dim=1)[0].tolist()
                st.image(processed,caption="Input elaborato")
                st.success("Inferenza tecnica completata.")
                st.caption("Canali grezzi del modello, non interpretabili clinicamente. Preprocessing e mappatura delle classi non verificati.")
                for i,s in enumerate(scores):
                    st.write(f"Canale {i}: {s:.4f}")
        except Exception as exc:
            st.error("Inferenza non disponibile. Nessun risultato prodotto.")
            st.caption(type(exc).__name__)
st.markdown("[Modello originale e licenza AGPL-3.0](https://huggingface.co/dawahealth/anemia_screeniing) · [Codice sorgente](https://github.com/alessiah9700-cmyk/anemia-lab)")
