from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import pandas as pd


def plot_training_curves(
        history: Union[Dict, 'tf.keras.callbacks.History'],
        metrics: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (14, 5),
        save_path: Optional[str] = None
    ) -> plt.Figure:

    """
    Plot training and validation curves.
    
    Args:
        history: Training history dict or Keras History object
        metrics: Metrics to plot (None = all)
        figsize: Figure size
        save_path: Optional save path
        
    Returns:
        Matplotlib figure
    """
    # Extract history dict
    if hasattr(history, 'history'):
        history = history.history
    
    # Determine metrics to plot
    if metrics is None:
        # Get all metrics (excluding val_ versions)
        metrics = [k for k in history.keys() if not k.startswith('val_')]
    
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    if n_metrics == 1:
        axes = [axes]
    
    for ax, metric in zip(axes, metrics):
        train_values = history[metric]
        val_metric = f'val_{metric}'
        val_values = history.get(val_metric, None)
        
        epochs = range(1, len(train_values) + 1)
        
        # Plot training
        ax.plot(epochs, train_values, 'o-', label=f'Train', linewidth=2)
        
        # Plot validation if available
        if val_values is not None:
            ax.plot(epochs, val_values, 's-', label=f'Val', linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11)
        ax.set_title(f'{metric.replace("_", " ").title()}', fontsize=12,
                    fontweight='bold')
        ax.legend(loc='best')
        ax.grid(alpha=0.3)
    
    fig.suptitle('Training Progress', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def compare_experiments(
        experiments: Dict[str, Dict],
        metric: str = 'val_accuracy',
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
    """
    Compare multiple experiments.
    
    Args:
        experiments: Dict of {experiment_name: history_dict}
        metric: Metric to compare
        figsize: Figure size
        save_path: Optional save path
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    for exp_name, history in experiments.items():
        if metric in history:
            epochs = range(1, len(history[metric]) + 1)
            ax.plot(epochs, history[metric], 'o-', label=exp_name,
                   linewidth=2, markersize=4)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(f'Experiment Comparison: {metric}',
                fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def show_image_grid(
            images: Union[np.ndarray, tf.Tensor, List],
            labels: Optional[Union[np.ndarray, List]] = None,
            figsize: Tuple[int, int] = (15, 15),
            save_path: Optional[str] = None
    ) -> Optional[plt.Figure]:
    """
    Display images in a grid.
    
    Args:
        images: Array or list of images (H, W, C)
        labels: Optional labels for each image
        figsize: Figure size in inches
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure object
    """
    # Convert to numpy if tensor
    if isinstance(images, tf.Tensor):
        images = images.numpy()
    
    # Convert list of tensors to list of numpy arrays
    if isinstance(images, List):
        images = [img.numpy() if isinstance(img, tf.Tensor) else img for img in images]

    n_images = len(images)
    
    # Auto-calculate grid size
    cols = int(np.ceil(np.sqrt(n_images)))
    rows = int(np.ceil(n_images / cols))
    grid_size = (rows, cols)
    
    rows, cols = grid_size
    
    # Create figure
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.array(axes).flatten()
    
    for idx, ax in enumerate(axes):
        if idx < n_images:
            # Display image
            img = images[idx]
            
            # Handle different image formats
            if img.dtype == np.float32 or img.dtype == np.float64:
                img = np.clip(img, 0, 1)
            elif img.dtype == np.uint8:
                img = img / 255
            
            ax.imshow(img)
            
            # Add label if available
            if labels is not None:
                label = labels[idx]
                label_text = f"Class {label}"
                ax.set_title(label_text, fontsize=10)
            
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved to {save_path}")
        return
    
    return fig


def show_augmentation_comparison(
        original_image: Union[np.ndarray, tf.Tensor],
        augmented_image: Union[np.ndarray, tf.Tensor],
        figsize: Tuple[int, int] = (16, 4),
        save_path: Optional[str] = None
    ) -> Optional[plt.Figure]:
    """
    Show original image side-by-side with multiple augmented versions.
    
    Args:
        original_image: Original image (H, W, C)
        augmented_image: Augmented image (H, W, C)
        figsize: Figure size
        save_path: Optional path to save
        
    Returns:
        Matplotlib figure
    """

    # Create figure
    n_cols = 2
    fig, axes = plt.subplots(1, n_cols, figsize=figsize)
    
    if isinstance(original_image, tf.Tensor):
        original_image = original_image.numpy()

    # Show original
    axes[0].imshow(original_image)
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Convert tensor to numpy if needed
    if isinstance(augmented_image, tf.Tensor):
        augmented_image = augmented_image.numpy()
        
    axes[1].imshow(augmented_image)
    axes[1].set_title(f'Aug 1', fontsize=12)
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        return
    
    return fig


def plot_class_distribution(
        labels: Union[np.ndarray, List],
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
    """
    Plot bar chart of class frequencies.
    
    Args:
        labels: Array of labels
        figsize: Figure size
        save_path: Optional save path
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Count frequencies
    unique, counts = np.unique(labels, return_counts=True)
    
    # Create class names if not provided
    class_names = [f"Class {i}" for i in unique]
    
    # Plot bars
    bars = ax.bar(range(len(unique)), counts, color=self.colors[:len(unique)])
    ax.set_xticks(range(len(unique)))
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}',
               ha='center', va='bottom', fontsize=10)
    
    # Add statistics text
    total = len(labels)
    stats_text = f"Total: {total} | Classes: {len(unique)} | "
    stats_text += f"Avg per class: {total/len(unique):.1f}"
    ax.text(0.5, 0.98, stats_text,
           transform=ax.transAxes,
           ha='center', va='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3),
           fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig



def create_summary_table(
        data: pd.DataFrame,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
    """
    Create summary statistics table.
    
    Args:
        data: DataFrame
        save_path: Optional path to save as CSV
        
    Returns:
        DataFrame with summary stats
    """
    # Get numerical columns
    numerical_cols = data.select_dtypes(include=[np.number]).columns
    
    # Create summary
    summary = data[numerical_cols].describe().T
    summary['missing'] = data[numerical_cols].isnull().sum()
    summary['dtype'] = data[numerical_cols].dtypes
    
    # Reorder columns
    summary = summary[['count', 'missing', 'mean', 'std', 'min',
                      '25%', '50%', '75%', 'max', 'dtype']]
    
    if save_path:
        summary.to_csv(save_path)
        print(f"✓ Summary saved to {save_path}")
    
    return summary


def plot_pca(
        embeddings: np.ndarray,
        n_components: int = 2,
        labels: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (12, 10),
        save_path: Optional[str] = None
    ) -> plt.Figure:
    """
    Plot PCA projection of embeddings.
    
    Args:
        embeddings: Embedding vectors
        labels: Optional labels
        class_names: Optional class names
        n_components: Number of PCA components (2 or 3)
        figsize: Figure size
        save_path: Optional save path
        
    Returns:
        Matplotlib figure
    """
    # Compute PCA
    pca = PCA(n_components=n_components)
    embeddings_pca = pca.fit_transform(embeddings)
    
    # Create figure
    if n_components == 2:
        fig, ax = plt.subplots(figsize=figsize)
        
        if labels is not None:
            unique_labels = np.unique(labels)
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            
            for idx, label in enumerate(unique_labels):
                mask = labels == label
                label_name = f'Class {label}'
                
                ax.scatter(embeddings_pca[mask, 0],
                          embeddings_pca[mask, 1],
                          c=[colors[idx]],
                          label=label_name,
                          alpha=0.6,
                          s=30)
            
            ax.legend(loc='best', ncol=2)
        else:
            ax.scatter(embeddings_pca[:, 0], embeddings_pca[:, 1],
                      alpha=0.6, s=30)
        
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
                     fontsize=12)
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})',
                     fontsize=12)
        ax.set_title('PCA Projection', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
    
    else:  # 3D
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        if labels is not None:
            unique_labels = np.unique(labels)
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
            
            for idx, label in enumerate(unique_labels):
                mask = labels == label
                label_name = f'Class {label}'
                
                ax.scatter(embeddings_pca[mask, 0],
                          embeddings_pca[mask, 1],
                          embeddings_pca[mask, 2],
                          c=[colors[idx]],
                          label=label_name,
                          alpha=0.6,
                          s=30)
            
            ax.legend(loc='best')
        else:
            ax.scatter(embeddings_pca[:, 0],
                      embeddings_pca[:, 1],
                      embeddings_pca[:, 2],
                      alpha=0.6, s=30)
        
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax.set_zlabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})')
        ax.set_title('PCA Projection (3D)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_cnn_filters(
        model: tf.keras.Model,
        layer_name: str,
        max_filters: int = 32,
        figsize: Tuple[int, int] = (16, 16),
        save_path: Optional[str] = None
    ) -> plt.Figure:
    """
    Visualize CNN filters.
    
    Args:
        model: Keras model
        layer_name: Convolutional layer name
        max_filters: Maximum filters to show
        figsize: Figure size
        save_path: Optional save path
        
    Returns:
        Matplotlib figure
    """
    # Get layer
    layer = model.get_layer(layer_name)
    filters = layer.get_weights()[0]
    
    # Normalize filters
    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min)
    
    # Calculate grid
    n_filters = min(max_filters, filters.shape[-1])
    n_cols = 8
    n_rows = int(np.ceil(n_filters / n_cols))
    
    # Plot
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten()
    
    for i in range(n_filters):
        ax = axes[i]
        
        # Get filter
        f = filters[:, :, 0, i]  # First input channel
        
        ax.imshow(f, cmap='gray')
        ax.axis('off')
        ax.set_title(f'F{i}', fontsize=8)
    
    # Hide unused subplots
    for i in range(n_filters, len(axes)):
        axes[i].axis('off')
    
    fig.suptitle(f'Filters: {layer_name}', fontsize=16, y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_layer_activations(
        model: tf.keras.Model,
        image: np.ndarray,
        layer_names: Optional[List[str]] = None,
        max_filters: int = 8,
        figsize: Tuple[int, int] = (16, 12),
        save_path: Optional[str] = None
    ) -> plt.Figure:
    """
    Visualize layer activations.
    
    Args:
        model: Keras model
        image: Input image
        layer_names: Layers to visualize (None = all conv layers)
        max_filters: Max filters to show per layer
        figsize: Figure size
        save_path: Optional save path
        
    Returns:
        Matplotlib figure
    """
    # Get layer names if not provided
    if layer_names is None:
        layer_names = [layer.name for layer in model.layers
                      if 'conv' in layer.name.lower()]
    
    # Create activation model
    layer_outputs = [model.get_layer(name).output for name in layer_names]
    activation_model = tf.keras.Model(inputs=model.input,
                                     outputs=layer_outputs)
    
    # Get activations
    img_array = np.expand_dims(image, axis=0)
    activations = activation_model.predict(img_array)
    
    # Plot
    n_layers = len(layer_names)
    fig, axes = plt.subplots(n_layers, max_filters, figsize=figsize)
    
    for layer_idx, (activation, layer_name) in enumerate(zip(activations, layer_names)):
        n_filters = min(max_filters, activation.shape[-1])
        
        for filter_idx in range(n_filters):
            ax = axes[layer_idx, filter_idx] if n_layers > 1 else axes[filter_idx]
            
            # Get filter activation
            filter_activation = activation[0, :, :, filter_idx]
            
            # Normalize
            filter_activation -= filter_activation.mean()
            filter_activation /= (filter_activation.std() + 1e-5)
            filter_activation *= 64
            filter_activation += 128
            filter_activation = np.clip(filter_activation, 0, 255).astype('uint8')
            
            ax.imshow(filter_activation, cmap='viridis')
            ax.axis('off')
            
            if filter_idx == 0:
                ax.set_ylabel(layer_name, fontsize=10, rotation=0,
                             ha='right', va='center')
    
    fig.suptitle('Layer Activations', fontsize=16, y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
