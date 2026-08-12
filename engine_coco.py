import os
import torch
from tqdm.auto import tqdm
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from imagenet_data import VAL_TRANSFORM
import numpy as np
from sklearn.metrics import average_precision_score
from COCO_data import CATEGORIES, test_tf

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def one_train_epoch(model, loss_fn, optimizer, scaler, train_loader, device):

  model.train()

  running, seen=0.0,0

  for i, (x, y) in enumerate(tqdm(train_loader)):
    x=x.to(device)
    y=y.to(device)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
      logits=model(x)
      train_loss=loss_fn(logits,y)

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(train_loss).backward()
    scaler.step(optimizer)
    scaler.update()

    running+=train_loss.item()*x.size(0)
    seen+=x.size(0)
    #print(f"Epoch : {epoch}, [{i}/{len(train_loader)}], loss={running/seen:.4f}")
  

  return running/seen

def evaluate(model, loss_fn, test_loader, device):

  model.eval()
  with torch.inference_mode():
    all_targets, all_logits, running, seen=[], [],0.0,0
    for images, labels in tqdm(test_loader, desc="Testing..."):
      images=images.to(device)
      all_t=labels.to(device)
      with torch.autocast("cuda", dtype=torch.bfloat16):
        logits=model(images)

      running+=loss_fn(logits,all_t).item()*images.size(0)
      seen+=images.size(0)
      all_logits.append(logits.float().cpu())
      all_targets.append(all_t.cpu())

    scores=torch.cat(all_logits).numpy()
    labels=torch.cat(all_targets).numpy()

    APS=[average_precision_score(labels[:,c],scores[:,c]) for c in range(labels.shape[1]) if labels[:,c].sum()>0]
    mAP=float(np.mean(APS))

    preds=(torch.sigmoid(torch.cat(all_logits)) > 0.5).numpy()
    tp=(preds*labels).sum()
    OF1 = float(2 * tp / (preds.sum() + labels.sum() + 1e-9))

  return running/seen, mAP, OF1



def save_checkpoint(state, filename):
  """Call this as : save_checkpoint({"model": model.state_dict(),
                 "opt": optimizer.state_dict(),
                 "epoch": epoch}, "checkpoints/last.pt")"""
  tmp=str(filename)+".tmp"
  torch.save(state,tmp)
  os.replace(tmp,filename)

def predict(model, img, device, topk=10, categories=CATEGORIES, transform=test_tf):
  """img_tensor must be of shape (1, 3, height, width), output of Image.open(img_path)"""
  if img.dim()==3:
    img=img.unsqueeze(0)
  x=NORM(img.float().div(255)).to(device)
  model.eval()
  with torch.inference_mode():
    preds=torch.sigmoid(model(x)).squeeze(0)
  probs, idx=torch.topk(preds, k=topk)
  return probs.squeeze(), [categories[i] for i in idx.cpu()]

def prediction_graph(model, img_batch, device, categories=None, topk=10, transform=test_tf):
  """Generate a summary graph for one model, showing pictures on the left with predictions on the right."""
  probs_list, cats_list = [], []
  for i in range(len(img_batch)):
    probs, cats=predict(model, img_batch[i], device, topk, CATEGORIES, transform)
    probs_list.append(probs)
    cats_list.append(cats)
  fig, axes= plt.subplots(figsize=(10, 4.5*len(img_batch)), nrows=len(img_batch), ncols=2, squeeze=False)
  for i in range (len(img_batch)):
    img=img_batch[i]
    axes[i,0].imshow(img.permute(1,2,0))
    if categories is not None:
      cats_in_pic=[]
      for k in range(len(categories[i])):
        if categories[i][k]==1.0:
          cats_in_pic.append(CATEGORIES[k])
      print(cats_in_pic)
      print(cats_list[i])
      axes[i,0].set_title(categories[i])
      colors=[]
      for cat in cats_list[i]:
        colors.append("red") if cat in cats_in_pic else colors.append("blue")
    axes[i,1].barh(cats_list[i], probs_list[i], color=colors)
    axes[i,1].invert_yaxis()
    axes[i,1].axvline(x=0.5, color="red", linestyle="--")
    plt.tight_layout()

def prediction_graph_list(models: list, img_batch, device, categories=None, topk=10, transform=test_tf):
  """Generate a summary graph for several models, following the same idea as prediction_graph. Pass models as a list. Can get cluttered if too many models are passed."""
  probs_list_all_models, cats_list_all_models = [], []
  for m in range(len(models)):
    probs_list, cats_list= [], []
    for i in range(len(img_batch)):
      probs, cats=predict(models[m], img_batch[i], device, topk, CATEGORIES, transform)
      probs_list.append(probs)
      cats_list.append(cats)
    probs_list_all_models.append(probs_list)
    cats_list_all_models.append(cats_list)
  fig, axes= plt.subplots(figsize=(7.5*len(models), 4.5*len(img_batch)), nrows=len(img_batch), ncols=len(models)+1, squeeze=False)
  for i in range (len(img_batch)):
    img=np.array(Image.open(img_batch[i]).convert("RGB"))
    axes[i,0].imshow(img)
    if categories:
      axes[i,0].set_title(categories[i])
      colors=[]
      for m in range(len(models)):
        colors.append(["red" if categories[i]==cats_list_all_models[m][i][j] else "blue" for j in range(len(cats_list[i]))])
    else:
      colors=[]
      for m in range(len(models)):
        colors.append(["blue" for j in range(len(cats_list[i]))])


    for m in range(len(models)):
      axes[i,m+1].barh(cats_list_all_models[m][i], probs_list_all_models[m][i], color=colors[m])
      axes[i,m+1].invert_yaxis()
      axes[i,m+1].set_title(f"{models[m].__class__.__name__}")
    plt.tight_layout()
