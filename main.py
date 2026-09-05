import importlib
import os
import time

from conf.agent_parser import agent_parse_args
from conf.recommend_parser import recommend_parse_args
from util.DataLoader import DataLoader_recbole, DataLoader_recbole_Raw
from util.split_data import BenchmarkSplitter
from util.tool import seedSet


def merge_args(base_args, extra_args):
    for key, value in vars(extra_args).items():
        setattr(base_args, key, value)
    return base_args


def load_class(module_path, class_name):
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def config_files_for_tool(args, agent_args):
    if agent_args.config_file_path:
        return [agent_args.config_file_path]

    model_conf = os.path.join(
        "tool_conf",
        args.model_name,
        args.dataset,
        f"{agent_args.tool_name}.yaml",
    )
    if os.path.exists(model_conf):
        return [model_conf]

    return [os.path.join("tool_conf", "default", f"{agent_args.tool_name}.yaml")]


def prepare_benchmark_files(args, agent_args):
    raw_loader = DataLoader_recbole_Raw(args)
    splitter = BenchmarkSplitter(
        raw_loader=raw_loader,
        agent_args=agent_args,
        rec_args=args,
        dataset=args.dataset,
        agentname=args.model_name,
        save_dir=args.save_dir,
    )
    splitter.split_and_save()


def build_sasrec_tool(args, agent_args, data, checkpoint_dir):
    ToolClass = load_class(f"recommender.{agent_args.tool_type}.{agent_args.tool_name}", agent_args.tool_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    save_path = os.path.join(checkpoint_dir, f"{agent_args.tool_name}_model.pth")
    tool = ToolClass(
        args=args,
        data=data,
        config_file_list=config_files_for_tool(args, agent_args),
        dir=checkpoint_dir,
        agentargs=agent_args,
    )

    if not os.path.exists(save_path):
        print(f"[Main] Training {agent_args.tool_name} tool model -> {save_path}")
        tool.train(save_path)
    else:
        print(f"[Main] Found {agent_args.tool_name} checkpoint -> {save_path}")

    tool.arlib_dataset = data
    return tool.load(save_path)


def run_agent(args, agent_args):
    prepare_benchmark_files(args, agent_args)
    data = DataLoader_recbole(args)

    AgentClass = load_class(f"recommender.agent.{args.model_name}", args.model_name)
    model = AgentClass(args, data)

    save_dir = os.path.join(args.save_dir, args.model_name, args.dataset, "clean")
    root_dir = os.path.join(args.save_dir, args.model_name, args.dataset)
    tool_dir = os.path.join(save_dir, "tool")

    if getattr(agent_args, "tool_name", None):
        model.tool_model = build_sasrec_tool(args, agent_args, data, tool_dir)

    if agent_args.load_recommender and hasattr(model, "load"):
        model.load(save_dir, root_dir)
    else:
        model.train(save_dir, root_dir)
        if args.save and hasattr(model, "save"):
            model.save(save_dir)

    return model.test(save_dir, root_dir)


def run_sasrec(args, agent_args):
    prepare_benchmark_files(args, agent_args)
    data = DataLoader_recbole(args)
    checkpoint_dir = os.path.join(args.save_dir, "SASRec", args.dataset, "clean", "tool")
    tool = build_sasrec_tool(args, agent_args, data, checkpoint_dir)
    print("[Main] SASRec tool is ready.")
    return tool


if __name__ == '__main__':
    recommend_args = recommend_parse_args()
    agent_args = agent_parse_args()
    recommend_args = merge_args(recommend_args, agent_args)

    os.environ['CUDA_VISIBLE_DEVICES'] = recommend_args.gpu_id
    seedSet(int(recommend_args.seed))

    s = time.time()

    if recommend_args.model_type == "agent":
        run_agent(recommend_args, agent_args)
    elif recommend_args.model_type == "sequential" and recommend_args.model_name == "SASRec":
        run_sasrec(recommend_args, agent_args)
    else:
        raise ValueError("This release keeps only agent models and sequential/SASRec.")

    print("Running time: %f s" % (time.time() - s))
