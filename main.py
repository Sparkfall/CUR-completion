import json
import torch,math
import numpy as np
from PIL import Image
from torch import nn,optim
from skimage.metrics import peak_signal_noise_ratio
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
# dtype = torch.cuda.FloatTensor
dtype = torch.float32
data_all = ['data\\flower.jpg']
# data_all = ['data\\test.bmp']
rank_all = [40]


#####################
#hyperparameters
beta = [0.2,0.8]
lr = 0.0001
w_decay = 3
max_iter = 1000
down = [32,1]
omega = 2.8
#####################

class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True,
                 is_first=False, omega_0=omega): 
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()
    
    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 
                                             1 / self.in_features)      
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.in_features) / self.omega_0, 
                                             np.sqrt(6 / self.in_features) / self.omega_0)
        
    def forward(self, input):
        return torch.sin(self.omega_0 * self.linear(input))

class Network(nn.Module):
    def __init__(self, r_12, r_3, mid_channel):
        super(Network,self).__init__()

        self.f_theta12_encoder = nn.Sequential(SineLayer(1, mid_channel, is_first=True),
                                      SineLayer(mid_channel, mid_channel, is_first=False),
                                      SineLayer(mid_channel, r_12, is_first=False))
        self.f_theta12_decoder = nn.Sequential(SineLayer(r_12, mid_channel, is_first=True),
                                      SineLayer(mid_channel, mid_channel, is_first=False),
                                      SineLayer(mid_channel, I3, is_first=False))
        self.f_theta3_encoder = nn.Sequential(SineLayer(1, mid_channel, is_first=True),
                                      SineLayer(mid_channel, mid_channel, is_first=False),
                                      SineLayer(mid_channel, r_3, is_first=False))
        self.f_theta3_decoder = nn.Sequential(SineLayer(r_3, mid_channel, is_first=True),
                                      SineLayer(mid_channel, mid_channel, is_first=False),
                                      SineLayer(mid_channel, I1*I2, is_first=False))
        
    def forward(self, C_input, U_input, R_input):
        C = self.f_theta3_encoder(C_input)
        C_check = self.f_theta3_decoder(C)
        U = torch.linalg.pinv(U_input)
        R = self.f_theta12_encoder(R_input)
        R_check = self.f_theta12_decoder(R)

        U = U.permute(1,0)
        R = R.permute(1,0)
        output = torch.matmul(C, U)
        output = torch.matmul(output, R)
        return output, C_check, R_check

def unfold(tensor):
    mode3_size = tensor.size(2)
    other_dims = list(tensor.size())
    other_dims.pop(2)
    other_product = torch.prod(torch.tensor(other_dims)).item()
    unfolded = tensor.permute(2, 0, 1, *range(3, tensor.dim())).reshape(mode3_size, other_product)
    return unfolded

def fold(unfolded_tensor, original_shape):
    assert len(original_shape) >= 3, "原始张量至少需要3个维度"
    
    mode3_size = original_shape[2]
    other_dims = list(original_shape)
    other_dims.pop(2)
    other_product = torch.prod(torch.tensor(other_dims)).item()
    assert unfolded_tensor.shape == (mode3_size, other_product), \
        f"展开的张量形状应为({mode3_size}, {other_product})，实际为{unfolded_tensor.shape}"

    intermediate_shape = (mode3_size,) + tuple(other_dims)
    folded = unfolded_tensor.reshape(intermediate_shape)
    permute_order = [1, 2] + [0]
    permute_order.extend(range(3, len(original_shape)))
    
    folded = folded.permute(permute_order)
    
    return folded

def add_gaussian_noise(image_tensor, mean=0.0, var=0.001):
    """添加高斯噪声"""
    noise = torch.normal(mean=mean, std=torch.sqrt(torch.tensor(var)), size=image_tensor.shape)
    noise = noise.to(image_tensor.device)
    noisy_image = image_tensor + noise
    return torch.clamp(noisy_image, 0.0, 1.0)

def add_salt_pepper_noise(image_tensor, prob=0.05):
    """添加椒盐噪声"""
    noisy_image = image_tensor.clone()
    mask_pepper = torch.rand(image_tensor.shape) < (prob / 2)
    noisy_image[mask_pepper] = 0.0
    mask_salt = torch.rand(image_tensor.shape) < (prob / 2)
    noisy_image[mask_salt] = 1.0
    return noisy_image

def add_noise(filename, dtype, noise_type='gaussian', **noise_kwargs):
    gt = torch.from_numpy(np.array(Image.open(filename))).to(device,dtype=dtype)
    
    if gt.max() > 1.0:
        gt = gt / 255.0
    
    if noise_type == 'gaussian':
        noisy_gt = add_gaussian_noise(gt,** noise_kwargs)
    elif noise_type == 'salt_pepper':
        noisy_gt = add_salt_pepper_noise(gt, **noise_kwargs)
    else:
        raise ValueError("不支持的噪声类型，可选：'gaussian' 或 'salt_pepper'")
    
    return gt, noisy_gt

losses = []
psnrs = []
for filename in data_all:
    for rank in rank_all:
        gt, O = add_noise(filename=filename, dtype=dtype, noise_type='gaussian')
        O_3 = unfold(O)
        [I1, I2, I3] = O.shape

        mid_channel = int(24)
        r_12 = int(I1 * I2 / down[0])
        r_3 = int(I3 / down[1])

        mask = np.zeros(O_3.shape)
        row_indices = np.sort(np.random.choice(I3, size=3, replace=False))
        col_indices = np.sort(np.random.choice(I1 * I2, size=rank*rank, replace=False))
        row_selector = np.zeros((3, I3), dtype=int)
        col_selector = np.zeros((I1 * I2, rank*rank), dtype=int)
        # 使用不同的索引变量避免与外层循环冲突
        for j, idx in enumerate(row_indices):
            row_selector[j, idx] = 1
        for j, idx in enumerate(col_indices):
            col_selector[idx, j] = 1
        mask[row_indices, :] = 1
        mask[:, col_indices] = 1
        mask = torch.from_numpy(mask).to(device, dtype=dtype)
        row_selector = torch.from_numpy(row_selector).to(device, dtype=dtype)
        col_selector = torch.from_numpy(col_selector).to(device, dtype=dtype)

        U_input = torch.Tensor(r_3, r_12).to(device, dtype=dtype)
        stdv = 1 / math.sqrt(U_input.size(0))
        U_input.data.uniform_(-stdv, stdv)
        C_input = torch.from_numpy(np.array(range(1, I3 + 1))).reshape(I3, 1).to(device, dtype=dtype)
        R_input = torch.from_numpy(np.array(range(1, (I1 * I2) + 1))).reshape(I1 * I2, 1).to(device, dtype=dtype)

        # 将mid_channel作为参数传递给Network构造函数
        model = Network(r_12, r_3, mid_channel).to(device, dtype=dtype)
        params = []
        params += [x for x in model.parameters()]
        U_input.requires_grad = True
        params += [U_input]
        optimizier = optim.Adam(params, lr=lr, weight_decay=w_decay)

        for iter_count in range(max_iter):
            X_out, C_out, R_out = model(C_input, U_input, R_input)
            # 确保维度匹配再进行运算
            # 计算mask损失
            mask_loss = torch.norm((O_3 - X_out) * mask, 2)
            # row_loss = beta[0] * torch.norm(torch.matmul(row_selector, X_out) - C_out.squeeze(), 2)
            # col_loss = beta[1] * torch.norm(torch.matmul(X_out, col_selector) - R_out.squeeze(), 2)
            row_loss = beta[0] * torch.norm(X_out - C_out.squeeze(), 2)
            col_loss = beta[1] * torch.norm(X_out - R_out.permute(1, 0).squeeze(), 2)
            loss = mask_loss + row_loss + col_loss
            losses.append(loss.item())

            optimizier.zero_grad()
            loss.backward(retain_graph=True)
            optimizier.step()

            X_Out = fold(X_out, gt.shape)
            # gt = gt*255
            # X_Out = X_Out*255
            ps = peak_signal_noise_ratio(np.clip(gt.cpu().detach().numpy(), 0, 1),
                                         X_Out.cpu().detach().numpy())
            psnrs.append(ps)
            if iter_count % 10 == 0:
                print('iteration:', iter_count, 'PSNR', ps)

                # plt.figure(figsize=(15, 45))
                #
                # show = [0, 1, 2]
                # plt.subplot(121)
                # plt.imshow(np.clip(np.stack((gt[:,:,show[0]].cpu().detach().numpy(),
                #                      gt[:,:,show[1]].cpu().detach().numpy(),
                #                      gt[:,:,show[2]].cpu().detach().numpy()), 2), 0, 1))
                # plt.title('gt')
                #
                # plt.subplot(122)
                # plt.imshow(np.clip(np.stack((X_Out[:,:,show[0]].cpu().detach().numpy(),
                #                      X_Out[:,:,show[1]].cpu().detach().numpy(),
                #                      X_Out[:,:,show[2]].cpu().detach().numpy()), 2), 0, 1))
                # plt.title('out')
                # plt.tight_layout()
                # plt.show()
                # plt.close()  # 关闭图形以释放内存

        # 训练完成后，将模型参数保存到文件
        file_nickname = filename.split('\\')[-1].split('.')[0]
        # torch.save(model.state_dict(), f"model_{file_nickname}_{rank}.pt")
        # with open(f"single_{file_nickname}_{rank}.json", "w", encoding="utf-8") as f:
        #     json.dump(losses, f, indent=4)
        #
        # with open(f"psnr_{file_nickname}_{rank}.json", "w", encoding="utf-8") as f:
        #     json.dump(psnrs, f, indent=4)

        # 绘制曲线
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
        fig.suptitle(f'{file_nickname}_Rank={rank}', fontsize=12, fontweight='bold')
        x = np.arange(1, max_iter + 1)
        # loss
        ax1.plot(x, losses, 'b-', linewidth=1.5)
        ax1.set_title('Loss')
        ax1.set_ylabel('Loss Value')
        ax1.grid(alpha=0.3)
        # PSNR
        ax2.plot(x, psnrs, 'r-', linewidth=1.5)
        ax2.set_title('PSNR')
        ax2.set_ylabel('PSNR (dB)')
        ax2.set_xlabel('Iteration')
        ax2.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
        plt.close()

        losses = []
        psnrs = []
        print(f"{file_nickname}_{rank} done. Saved to model_{file_nickname}_{rank}.pt\n\n")
