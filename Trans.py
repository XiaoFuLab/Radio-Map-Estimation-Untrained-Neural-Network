import torch
import numpy as np
    
class TransformLog():
    
    def __init__(self, offset, scale=1.0):
        self.offset = offset
        self.scale = scale
        
    def trans(self, X):
        return torch.log(self.scale*X + self.offset)
    
    def inverse_trans(self, X_inv):
        return (torch.exp(X_inv) - self.offset)/self.scale

def extract_patches(image_batch: torch.Tensor, patch_size: int, stride: int) -> torch.Tensor:
    """Extract overlapping patches from a batch of grayscale images."""
    N, C, H, W = image_batch.shape
    patches = image_batch.unfold(2, patch_size, stride).unfold(3, patch_size, stride)
    patches = patches.contiguous().view(N, C, -1, patch_size, patch_size)
    return patches.permute(0, 2, 1, 3, 4)

def reconstruct_from_patches(patches: torch.Tensor, image_size: tuple, patch_size: int, stride: int) -> torch.Tensor:
    """Reconstruct the images from overlapping patches using averaging."""
    N, C, num_patches, patch_size, _ = patches.shape
    H, W = image_size
    reconstructed = torch.zeros(N, C, H, W, device=patches.device)
    count_map = torch.zeros(N, C, H, W, device=patches.device)
    
    idx = 0
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            reconstructed[:, :, i:i+patch_size, j:j+patch_size] += patches[:, :, idx, :, :]
            count_map[:, :, i:i+patch_size, j:j+patch_size] += 1
            idx += 1
    
    # Avoid division by zero by setting any zero entries in count_map to 1
    count_map = torch.clamp(count_map, min=1)
    
    reconstructed /= count_map
    return reconstructed



# def combine_patch(X, patch=False):
#     # Assuming X is your input tensor of shape (R * n * n, 1, I, J)
#     R = X.shape[0]//(num_patch**2)
#     I = X.shape[-2]
#     J = X.shape[-1]
#     # Step 1: Reshape to (R, n, n, 1, I, J)
#     X = X.view(R, num_patch, num_patch, 1, I, J)

#     if patch:
#         # Step 2: Permute to (R, 1, n, I, n, J)
#         X = X.permute(0, 3, 1, 4, 2, 5)
        
#         # Step 3: Reshape to (R, 1, n * I, n * J)
#         X = X.reshape(R, 1, num_patch * I, num_patch * J)
    
#         return X
#     else:
#         #Take average by adding the pad
#         B = torch.zeros(R, 1, (num_patch*(I-pad))+pad, (num_patch*(J-pad))+pad) .to(device)
        
#         for r in range(R):
#             prev_row = 0
#             row = patch_size - pad
#             for i in range(num_patch):
#                 prev_col = 0
#                 for j in range(num_patch):
#                     col = prev_col + patch_size - pad
#                     # print(prev_row,row+pad, prev_col,col+pad)
#                     # print(B[r, :, prev_row:row+pad, prev_col:col+pad].shape, X[r, i, j].shape)
#                     B[r, :, prev_row:row+pad, prev_col:col+pad] = ( X[r, i, j] + B[r, :, prev_row:row+pad, prev_col:col+pad] )/2
#                     # print(B[r, :, prev_row:row+pad, prev_col:col+pad][B[r, :, prev_row:row+pad, prev_col:col+pad] == 0.0])
                    
#                     prev_col = col
        
#                 prev_row = row
#                 row = prev_row + patch_size - pad

#         final = B[:, :, pad:, pad:]
#         # print(final)
        
#         return final