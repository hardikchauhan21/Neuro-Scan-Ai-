import numpy as np

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def generate_gradcam(model, image_tensor, original_image):

    # EfficientNet-B0 last feature block
    target_layers = [model.features[-1]]

    cam = GradCAM(
        model=model,
        target_layers=target_layers
    )

    output = model(image_tensor)

    target = output.argmax(dim=1).item()

    grayscale_cam = cam(
        input_tensor=image_tensor,
        targets=[ClassifierOutputTarget(target)]
    )[0]

    image = original_image.convert("RGB")
    image = image.resize((224,224))

    image = np.array(image).astype(np.float32) / 255.0

    visualization = show_cam_on_image(
        image,
        grayscale_cam,
        use_rgb=True
    )

    return visualization