#python 3.10
from models import data_loader, model_builder, trainer
from kobert_transformers.tokenization_kobert import KoBertTokenizer
import pandas as pd
from sklearn.model_selection import train_test_split as tts
import torch
from config.config import load_config
from utils.logging_config import setup_logging
import os

logger = setup_logging()

def run_training(args, device, model, tokenizer):
    """
    Runs the training and testing loop.
    """
    logger.info("Starting training...")
    df = pd.read_excel(os.path.join(args.dir_name, args.train_file))
    df = df[['atcl', 'tgid']].iloc[:100]

    dset_train, dset_test = tts(df, test_size=0.1, random_state=42)

    train_dataset = data_loader.SummarizationDataset(tokenizer, dset_train['atcl'], dset_train['tgid'], args, train=True)
    test_dataset = data_loader.SummarizationDataset(tokenizer, dset_test['atcl'], dset_test['tgid'], args, train=True)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, num_workers=1)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, num_workers=1)

    trainer_instance = trainer.Trainer(model, device, train_loader, test_loader, tokenizer, args)

    for e in range(args.epoch):
        logger.info(f"Epoch {e+1}/{args.epoch}")
        trainer_instance.train()
        trainer_instance.test()
        model_save_path = os.path.join(args.chk_point, f"model_epoch_{e}.pt")
        torch.save(model.state_dict(), model_save_path)
        logger.info(f"Model saved to {model_save_path}")
    logger.info("Training complete.")


def run_summarization(args, device, model, tokenizer):
    """
    Runs the summarization logic.
    """
    logger.info("Starting summarization...")
    df = pd.read_pickle(os.path.join(args.dir_name, args.valid_file))
    df = df[['atcl']].iloc[:100]

    summ_dataset = data_loader.SummarizationDataset(tokenizer, df['atcl'], args=args)
    summ_loader = torch.utils.data.DataLoader(summ_dataset, batch_size=args.batch_size, num_workers=1)

    trainer_instance = trainer.Trainer(model, device, None, None, tokenizer, args)

    # Load a trained model checkpoint if available
    if args.chk_point and os.path.exists(os.path.join(args.chk_point, "model_epoch_9.pt")):
        model.load_state_dict(torch.load(os.path.join(args.chk_point, "model_epoch_9.pt")))
        logger.info("Loaded model checkpoint for summarization.")

    ret = trainer_instance.summarize(summ_loader)

    df['summ'] = ret
    output_path = os.path.join(args.dir_name, 'result.xlsx')
    df.to_excel(output_path)
    logger.info(f"Summarization complete. Results saved to {output_path}")


if __name__ == '__main__':
    args = load_config()

    logger.info("Application start")
    logger.info(f"Arguments: {args}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    model = model_builder.Summarizer().to(device)
    tokenizer = KoBertTokenizer.from_pretrained('monologg/kobert',
                                                sp_model_kwargs={'nbest_size': -1, 'alpha': 0.6,
                                                                 'enable_sampling': True})

    os.makedirs(args.chk_point, exist_ok=True)

    if args.mode == "train":
        run_training(args, device, model, tokenizer)
    elif args.mode == "summarization":
        run_summarization(args, device, model, tokenizer)

    logger.info("Application end")
