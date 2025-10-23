import torch
from transformers import AdamW
from transformers.optimization import get_cosine_schedule_with_warmup as cosine_warmup
from torch import nn
from tqdm import tqdm
import numpy as np
import math

class Trainer(nn.Module):
    def __init__(self, model, device, dset_train, dset_test, tokenizer, args=None):
        super(Trainer, self).__init__()

        self.batch_size = args.batch_size
        self.warmup_rate = args.warmup_rate
        self.epoch = args.epoch
        self.grad_norm = args.grad_norm
        self.learn_rate = args.learn_rate

        self.dset_train = dset_train
        self.dset_test = dset_test
        self.tokenizer = tokenizer

        self.device = device
        self.model = model

        self.no_decay = ['bias', 'LayerNorm.weight']
        self.optimizer_param = [
            {'params': [p for n, p in self.model.named_parameters() if not any(nd in n for nd in self.no_decay)], 'weight_decay': 0.01},
            {'params': [p for n, p in self.model.named_parameters() if any(nd in n for nd in self.no_decay)], 'weight_decay': 0.0}
        ]

        self.optimizer = AdamW(self.optimizer_param, lr=self.learn_rate)
        self.loss_fn = nn.BCELoss(reduction='none')

        if dset_train:
            self.train_len = len(self.dset_train) * self.epoch
            self.warmup_step = int(self.train_len * self.warmup_rate)
            self.scheduler = cosine_warmup(self.optimizer, num_warmup_steps=self.warmup_step, num_training_steps=self.train_len)

    def calc_acc(self, sent_score, label):
        slct_idx = np.argsort(-sent_score, 1)
        label = label.numpy()

        acc = 0.0
        for idx, itm in enumerate(slct_idx):
            post_idx = np.where(label[idx] == 1)
            res = np.in1d(itm, post_idx)
            acc += (res == True).sum()
        return 100 * (acc / len(label))

    def train(self):
        self.model.train()
        train_acc = 0.0
        train_loss = 0.0

        for batch_id, (_input_idx, _attention_mask, _cls_idx, _cls_mask, _label) in enumerate(tqdm(self.dset_train)):
            self.optimizer.zero_grad()

            input_idx = _input_idx.to(self.device)
            attention_mask = _attention_mask.to(self.device)
            cls_idx = _cls_idx.to(self.device)
            cls_mask = _cls_mask.to(self.device)
            label = _label.to(self.device)

            sent_score, cls_mask = self.model(input_idx, attention_mask, cls_idx, cls_mask)

            loss = self.loss_fn(sent_score, label.float())
            loss = (loss * cls_mask.float()).sum()
            train_loss += loss.item()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_norm)
            self.optimizer.step()
            self.scheduler.step()

            train_acc += self.calc_acc(sent_score.cpu().data.numpy(), label.cpu())

        print(f"train loop: loss {train_loss / len(self.dset_train)} acc {train_acc / len(self.dset_train)}")

    def test(self):
        self.model.eval()
        with torch.no_grad():
            test_loss = 0.0
            test_acc = 0.0

            for batch_id, (input_idx, attention_mask, _cls_idx, _cls_mask, _label) in enumerate(tqdm(self.dset_test)):
                input_idx = input_idx.to(self.device)
                attention_mask = attention_mask.to(self.device)
                cls_idx = _cls_idx.to(self.device)
                cls_mask = _cls_mask.to(self.device)
                label = _label.to(self.device)

                sent_score, cls_mask = self.model(input_idx, attention_mask, cls_idx, cls_mask)

                loss = self.loss_fn(sent_score, label.float())
                loss = (loss * cls_mask.float()).sum()
                test_loss += loss.item()

                sent_score = sent_score + cls_mask.float()
                sent_score = sent_score.cpu().data.numpy()
                test_acc += self.calc_acc(sent_score, label.cpu())

            print(f"test loop: loss {test_loss / len(self.dset_test)} acc {test_acc / len(self.dset_test)}")

    def summarize(self, dset_summ):
        self.model.eval()
        with torch.no_grad():
            pred_atcl = []

            for batch_id, (input_idx, attention_mask, _cls_idx, _cls_mask) in enumerate(tqdm(dset_summ)):
                input_idx = input_idx.to(self.device)
                attention_mask = attention_mask.to(self.device)
                cls_idx = _cls_idx.to(self.device)
                cls_mask = _cls_mask.to(self.device)

                sent_score, cls_mask = self.model(input_idx, attention_mask, cls_idx, cls_mask)

                sent_score = sent_score + cls_mask.float()
                sent_score = sent_score.cpu().data.numpy()
                slct_idx = np.argsort(-sent_score, 1)

                for idx, itm in enumerate(slct_idx):
                    pred_stnc = []
                    # Assuming input_ids are padded to the same length in the batch
                    decoded_tokens = self.tokenizer.decode(input_idx[idx], skip_special_tokens=False)
                    src_stnc = decoded_tokens.split('[SEP]')

                    for jtm in itm[:len(src_stnc)]:
                        try:
                            candid = src_stnc[jtm]
                            pred_stnc.append(candid)
                        except IndexError:
                            pass

                    rel_len = math.ceil(len(src_stnc) * 0.3)
                    pred_stnc = ''.join(pred_stnc[:rel_len])
                    pred_stnc = pred_stnc.replace('[CLS]', '').replace('[SEP]', '').replace('[UNK]', '').replace('[PAD]', '').strip()
                    pred_atcl.append(pred_stnc)
            return pred_atcl
