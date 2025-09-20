import os
import time

import torch
import numpy as np

import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F

from trajpred_project.vector_transformer.utils import config
from trajpred_project.vector_transformer.utils.dataset import GraphDataset, GraphData
from trajpred_project.vector_transformer.vectornet.transformer_net import TransformerModel

if __name__ == "__main__":
    # Set seed
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    
    # Get training set
    train_data = GraphDataset(config.TRAIN_PATH).shuffle()
    
    # Get validation set
    validate_data = GraphDataset(config.TRAIN_PATH)
    
    def collate_fn(batch):
        x_list = []
        y_list = []
        batch_sizes = []
        
        for data in batch:
            x_list.append(data.x)
            y = data.y.view(-1, config.NUM_FUTURE_POSES * 2)
            y_list.append(y[0]) 
            batch_sizes.append(data.x.size(0))
        
        y = torch.stack(y_list)
        
        x = torch.cat(x_list, dim=0)
        
        return {
            'x': x,
            'y': y,
            'batch_sizes': batch_sizes
        }

    train_loader = DataLoader(
        train_data,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )

    validate_loader = DataLoader(
        validate_data,
        batch_size=config.BATCH_SIZE,
        collate_fn=collate_fn
    )

    device = device = torch.device(
        'cuda:0' if torch.cuda.is_available() else 'cpu'
    )
    
    model = TransformerModel(
        in_channels=config.IN_CHANNELS,
        out_channels=config.OUT_CHANNELS,
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, 
        step_size=config.DECAY_LR_EVERY, 
        gamma=config.DECAY_LR_FACTOR
    )
    
    global_step = 0
    model.train()
    for epoch in range(config.EPOCHS):
        print(f"start training at epoch:{epoch}")
        
        acc_loss = .0
        num_samples = 1
        start_tic = time.time()
        
        for data in train_loader:
            # Move data to device
            x = data['x'].to(device)
            y = data['y'].to(device).to(torch.float32)
            batch_sizes = data['batch_sizes']
            
            optimizer.zero_grad()
            out = model(x, batch_sizes)
            
            loss = F.mse_loss(out, y)
            loss.backward()
            
            acc_loss += loss.item()
            num_samples += 1
            
            optimizer.step()
                        
            if (global_step + 1) % config.SHOW_EVERY == 0:
                loss_value = loss.item()
                learning_rate = optimizer.state_dict()['param_groups'][0]['lr']
                elapsed_time = time.time() - start_tic

                # Print training info
                print(f"epoch-{epoch}, step-{global_step}: "
                      f"loss: {loss_value:.3f}, "
                      f"lr:   {learning_rate:.6f}, "
                      f"time: {elapsed_time:.4f} sec")
            
            global_step += 1
            
        scheduler.step()
        
        # Print every epoch
        loss_value = acc_loss / num_samples
        learning_rate = optimizer.state_dict()['param_groups'][0]['lr']
        elapsed_time = time.time() - start_tic
        print(f"finished epoch {epoch}: "
              f"loss: {loss_value:.3f}, "
              f"lr:   {learning_rate:.6f}, "
              f"time: {elapsed_time:.4f} sec")
    
        # Save params to local
        if (epoch + 1) % 10 == 0:
            model_filename = f"transformer_model_epoch_{epoch+1:03d}.pth"
            os.makedirs(config.WEIGHT_PATH, exist_ok=True)
            model_path = os.path.join(config.WEIGHT_PATH, model_filename)
            torch.save(model.state_dict(), model_path)
