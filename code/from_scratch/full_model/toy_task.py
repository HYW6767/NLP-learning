import torch
import torch.nn as nn
import random
from .transformer import Transformer



def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)

set_seed(325)

def reverse(x):
    y=torch.zeros(x.size(0),x.size(1),dtype=torch.long)
    for b in range(x.size(0)):
            for l in range(x.size(1)):
                y[b,l]=x[b,y.size(1)-1-l]
    return y


def makedata(min,max,B,L):

    if min > max:
        raise ValueError("min应小于max")
    else:
            
        task_data=torch.randint(min,max,(B,L))

        target_data=reverse(task_data)
        # target_data=torch.zeros(B,L,dtype=torch.long)
        # for b in range(task_data.size(0)):
        #     for l in range(task_data.size(1)):
        #         target_data[b,l]=task_data[b,target_data.size(1)-1-l]
        return task_data,target_data


def reverse_new(x,lens):
    y=torch.zeros(x.size(0),x.size(1),dtype=torch.long)
    for b in range(x.size(0)):
            for l in range(lens[b]):
                y[b,l]=x[b,lens[b]-1-l]
    return y

def randmakedata(min,max,B,L_min,L_max):
    if min > max:
        raise ValueError("min应小于max")
    else:
        if L_min>L_max:
            raise ValueError("L_min应小于L_max")
        else:
            task_data=torch.randint(min,max,(B,L_max))

            # mask=torch.zeros(B,L_max)

            lens=torch.randint(L_min,L_max+1,(B,))

            # for i in range(mask.size(0)):
            #     for j in range(lens[i]):
            #         mask[i,j]=1
            mask = (torch.arange(L_max)[None, :] < lens[:, None]).long()

            task_data=task_data*mask
            
            target_data=reverse_new(task_data,lens)
            
            
            return task_data,target_data,mask

def test(min,max,L_min,L_max,n,model,device):
        correct=0
        tok_correct=0
        tok_total=0
        for i in range(1,n+1):
            model.eval()
            print(f"---------test{i}---------")
            L=random.randint(L_min,L_max)
            x=torch.randint(min,max,(1,L)).to(device)
            # x=torch.tensor([9,4,11,19,7,9,7,16,3,12,2,19])
            x_re=reverse(x).squeeze(0).to(device)
            pred=model(x).argmax(dim=-1)
            pred=pred[0].squeeze(0).to(device)
            n_ok = (pred == x_re).sum().item()
            tok_correct += n_ok
            tok_total += L
            print(f"input:{x.squeeze(0).tolist()}")
            print(f"target:{x_re.tolist()}")
            print(f"pred:{pred.tolist()}")
            if pred.tolist()==x_re.tolist():
                print("correct")
                correct+=1
            else:
                print("wrong")
        
        acc=correct/n
        print(f"本次测试共{n}次，综合准确率{acc*100:.2f}%，token准确率为{tok_correct/tok_total*100:.2f}%")


class TaskHeader(nn.Module):
    def __init__(self,vocab_size,d_model=768,dropout=0.1,h=12,n_layer=12,max_len=512):
        super().__init__()
        self.transformer=Transformer(vocab_size,d_model,dropout,h,n_layer,max_len)
        self.lin=nn.Linear(d_model,vocab_size)

    def forward(self,x,mask=None):
        x=self.transformer(x,mask)
        x=self.lin(x)
        return x

def main():

    DEVICE="cuda" if torch.cuda.is_available() else "cpu"

    print(f"使用设备：{DEVICE}")

    V=20
    
    B=1000

    L_min,L_max=6,12



    name="toytask"

    model=TaskHeader(V,64,0.1,4,2,16).to(DEVICE)

    criterion=nn.CrossEntropyLoss()

    EPOCHS=200

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print("开始训练")

    for epoch in range(1,EPOCHS+1):
        model.train()
        
        task,target,mask,=randmakedata(0,V,B,L_min,L_max)
        task=task.to(DEVICE)
        
        target=target.to(DEVICE)
        mask=mask.to(DEVICE)
        target_loss = target.clone()
        target_loss[mask == 0] = -100
        logits=model(task,mask)
        loss=criterion(logits.reshape(B*L_max,V),target_loss.reshape(B*L_max))
        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        if epoch==1 or epoch==5 or epoch%10==0:
            print(f"epoch={epoch},loss={loss:.2f}")


    model_fig={"name":name,
            "epoch":epoch,
            "loss":loss,
            "optimizer":optimizer.state_dict(),
            "model":model.state_dict(),
            }

    torch.save(model_fig,f"../experiments/checkpoints/toy_task/{model_fig['name']}_epoch{model_fig['epoch']}.pth")

    
    # print("---------test2---------")
    # x=torch.tensor([9,4,19,13,7,8,2]).unsqueeze(0).to(DEVICE)
    # x_re=reverse(x).squeeze(0).tolist()
    # pred=model(x).argmax(dim=-1)
    # pred=pred[0].tolist()
    # print(f"input:{x.squeeze(0).tolist()}")
    # print(f"target:{x_re}")
    # print(f"pred:{pred}")
    # if pred==x_re:
    #     print("correct")
    # else:
    #     print("wrong")

    test(0,V,L_min,L_max,10,model,DEVICE)

if __name__=="__main__":
    main()