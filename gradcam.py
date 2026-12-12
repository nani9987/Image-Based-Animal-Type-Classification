"""Grad-CAM generation for the final ConvNeXt feature block."""

from __future__ import annotations

import torch


def generate_gradcam(model, image_tensor):
    gradients = []
    activations = []

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    target_layer = model.features[-1][0]
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        output = model(image_tensor)
        predicted_class = int(torch.argmax(output, dim=1).item())
        model.zero_grad(set_to_none=True)
        output[0, predicted_class].backward()

        if not gradients or not activations:
            raise RuntimeError("Grad-CAM hooks did not receive model activations.")

        weights = torch.mean(gradients[0], dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations[0], dim=1).squeeze()
        cam = torch.relu(cam)
        maximum = torch.max(cam)
        if maximum <= 0:
            return torch.zeros_like(cam).detach().cpu().numpy()
        return (cam / maximum).detach().cpu().numpy()
    finally:
        forward_handle.remove()
        backward_handle.remove()
