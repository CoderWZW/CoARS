import argparse


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = v.lower()
    if v in ("true"):
        return True
    if v in ("false"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def recommend_parse_args():
    parser = argparse.ArgumentParser()

    # ===== dataset ===== #
    parser.add_argument("--dataset", nargs="?", default="ml100k", help="dataset name under data/clean/")
    parser.add_argument("--data_path", nargs="?", default="data/clean/", help="data path.")
    parser.add_argument("--training_data", nargs="?", default="/train.txt", help="training data path.")
    parser.add_argument("--val_data", nargs="?", default="/val.txt", help="validation data path.")
    parser.add_argument("--test_data", nargs="?", default="/test.txt", help="test data path.")
    parser.add_argument("--meta_file", nargs="?", default="/id2meta.json", help="user id mapping file.")
    parser.add_argument("--load_meta", type=str2bool, default=True, help="whether to load item metadata")
    parser.add_argument(
        "--split_data",
        type=str2bool,
        default=True,
        help="whether to split data into train/val/test (auto-enabled for agent mode)",
    )
    parser.add_argument(
        "--split_type",
        type=str,
        default="loo",
        help="data split method: [loo (leave-one-out), ratio (random ratio), temporal (by timestamp)]",
    )
    parser.add_argument("--test_ratio", type=float, default=0.1, help="test set ratio for ratio/temporal split methods")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="validation set ratio for ratio/temporal split methods")

    # ===== model ===== #
    parser.add_argument("--model_type", type=str, default="agent", help="[agent,sequential]")
    parser.add_argument(
        "--model_name",
        type=str,
        default="CoARS",
        help="agent model name, e.g. CoARS, AFL, RecoWorld, iAgent",
    )
    parser.add_argument("--maxEpoch", type=int, default=4, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="batch size")
    parser.add_argument("--emb_size", type=int, default=64, help="embedding size")
    parser.add_argument("--n_layers", type=int, default=2, help="number of gnn layers")
    parser.add_argument("--reg", type=float, default=1e-4, help="regularization weight")
    parser.add_argument("--lRate", type=float, default=0.005, help="learning rate")
    parser.add_argument("--dropout", type=bool, default=True, help="consider  dropout or not")
    parser.add_argument("--dropout_rate", type=float, default=0.3, help="ratio of  dropout")
    parser.add_argument("--cuda", type=bool, default=True, help="use gpu or not")
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu id")
    parser.add_argument("--seed", nargs="?", default=2018, help="random seed")
    parser.add_argument("--topK", nargs="?", default="1", help="topK")

    # ===== save model ===== #
    parser.add_argument("--load", type=str2bool, default=True, help="load existed model or not")
    parser.add_argument("--save", type=str2bool, default=True, help="save model or not")
    parser.add_argument("--save_dir", type=str, default="./modelsaved/", help="output directory for model")

    return parser.parse_known_args()[0]
