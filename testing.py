from visualize import show_image_grid

def test_image_classifiers(model, dataset, n_samples=2, show_false_only=False, show_image=True):
    test = dataset.unbatch().batch(1)
    for image, label in test.take(n_samples):
        pred = model(image)
        prediction = 1 if pred.numpy()[0][0] > 0.5 else 0
        title_info = f"True: {label.numpy()[0]}, Pred: {prediction} (Score: {pred.numpy()[0][0]:.2f})"
        if show_image:
            if show_false_only and prediction != label:
                fig = show_image_grid(image, [title_info], figsize=(6,6))
            elif not show_false_only:
                fig = show_image_grid(image, [title_info], figsize=(6,6))
        else:
            print(title_info)