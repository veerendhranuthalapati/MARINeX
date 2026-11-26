import numpy as np
import torch
from scripts.real_s1_scene_classifier import prepare_image,LABELS
from ml.evaluation.scene_classification import scene_classification_metrics
from ml.models.classifier import OilLookalikeClassifier

def test_context_input_and_classifier_contract():
    x=np.zeros((512,512,2),dtype=np.float32);x[...,0]=-50;x[...,1]=10
    y=prepare_image(x)
    assert y.shape==(2,256,256) and torch.all(y[0]==0) and torch.all(y[1]==1)
    assert np.all(x[...,0]==-50)
    model=OilLookalikeClassifier(in_channels=2).eval()
    with torch.no_grad():z=model(y[None])
    assert z.shape==(1,3) and torch.isfinite(z).all()
    assert LABELS=={'no_oil':0,'oil':1,'lookalike':2}

def test_classification_metrics_known_answers():
    labels=np.array([0,1,2,1]);p=np.eye(3)[labels]
    m=scene_classification_metrics(labels,p)
    assert m['balanced_accuracy']==1 and m['oil_average_precision']==1
    assert m['confusion_matrix']==[[1,0,0],[0,2,0],[0,0,1]]
