"""Tanh sensitivity only, for the existing outgoing-node layout."""
from types import MethodType
import torch


def _forward(self,X,xi,force_all_on=False,input_mask=None):
    # Use the same gate function including ReLU inside normalized ReQU.
    slab=self._slabs(xi)
    gates=self.events(xi)["gate"]
    layers=self.by_layer(torch.ones_like(gates) if force_all_on else gates)
    h=X[None].expand(len(xi),-1,-1)
    for i,(_,bias) in enumerate(self.layout.blocks):
        h=h*layers[i][:,None,:]
        if i==0 and input_mask is not None:
            h=h*input_mask.to(h)
        h=torch.bmm(h,self._weights(slab,i).transpose(1,2))+slab[:,None,bias]
        if i<len(layers)-1:
            h=torch.tanh(h)
    return h[...,0]


def use_tanh(decoder):
    if decoder.layout.groups or decoder.layout.widths[-1]!=1:
        raise ValueError("Tanh check needs node-only layout and scalar output")
    decoder.forward=MethodType(_forward,decoder)
    decoder.activation="tanh"
