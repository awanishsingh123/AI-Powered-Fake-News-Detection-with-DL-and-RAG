# Fine-Tuning FLAN-T5 on Climate Misinformation Classification Prompts

from datasets import load_dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments
)

# Load base FLAN-T5 model and tokenizer
model_name = "google/flan-t5-base"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Load custom fine-tuning dataset in JSONL format
# Each line contains {"input": "...", "output": "..."}
dataset = load_dataset("json", data_files={"train": "flan_t5_finetune_dataset.jsonl"})["train"]

def preprocess(example):
    """
    Tokenizes the input and output text for training.

    Parameters:
    - example: dict with keys "input" and "output"

    Returns:
    - dict with input_ids, attention_mask, and labels for training
    """
    inputs = tokenizer(
        example["input"],
        max_length=256,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        example["output"],
        max_length=32,
        truncation=True,
        padding="max_length"
    )

    inputs["labels"] = labels["input_ids"]
    return inputs

tokenized_dataset = dataset.map(preprocess, batched=True)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

training_args = TrainingArguments(
    output_dir="./flan-t5-finetuned-climate",   # where to save checkpoints
    per_device_train_batch_size=1,              # batch size per GPU
    num_train_epochs=1,                         # number of epochs
    learning_rate=3e-4,                         # learning rate
    weight_decay=0.01,                          # weight decay for regularization
    save_strategy="epoch",                      # save checkpoint after each epoch
    logging_steps=20,                           # log training every 20 steps
    report_to="none"                            # disable integration with external tools (e.g., wandb)
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
)

trainer.train()

trainer.save_model("./flan-t5-finetuned-climate")
