# Second model check

Before scoring either model, extend the same three tasks to HuggingFaceTB/SmolLM2-1.7B-Instruct, pinned at 31b70e2e869a7173562077fd711b654946d38674. This is a local extension after collecting Qwen's token IDs. Use its own chat template and stop ID, batches of ten, the same item and slot random numbers, and otherwise the unchanged generation and scoring protocol in fresh_qa_protocol.md. Each model has its own full-vote target. The six evaluations share questions and random inputs. Do not treat them as independent draws from a population of tasks.
