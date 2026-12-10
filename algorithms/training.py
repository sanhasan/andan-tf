import torch


def run_epoch(model, loader, criterion, device, optimizer=None, progress=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0
    correct = 0
    count = 0
    if progress is not None:
        model_name, previous_batches, total_batches = progress
        progress_step = max(1, round(total_batches * 0.05))

    with torch.set_grad_enabled(training):
        for batch_number, (images, labels) in enumerate(loader, start=1):
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            # Учитываем реальный размер батча, включая последний неполный.
            loss_sum += loss.detach() * len(labels)
            correct += (logits.detach().argmax(dim=1) == labels).sum()
            count += len(labels)

            if progress is not None:
                done = previous_batches + batch_number
                if done % progress_step == 0 or done == total_batches:
                    percent = 100 * done // total_batches
                    print(f"{model_name} | обучение {percent}% | {done}/{total_batches} батчей", flush=True)

    return loss_sum.item() / count, correct.item() / count
