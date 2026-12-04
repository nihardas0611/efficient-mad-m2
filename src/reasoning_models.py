import json

import numpy as np

from collections import Counter
from src.models import LanguageModel
from typing import List, Tuple, Dict, Any, Callable
from src.prompts import *
from src.utils import if_reach_consensus, extract_answers, dataset_2_process_fn, extract_with_label, normalize_answer


class MultiAgentDebate:
    
    def __init__(self, agent:LanguageModel, dataset_name:str, num_agents:int, max_round:int, prune_strategy:str, strict:bool=False,
                 early_stop:bool=False, gate_tau:float=0.02) -> None:
        self.agent = agent
        self.num_agents = num_agents
        self.max_round = max_round
        self.prune_strategy = prune_strategy
        self.strict = strict
        self.dataset_2_process_fn = dataset_2_process_fn(dataset_name)
        # [EXT] Adaptive early stopping: questions whose agents all agree stop debating.
        self.early_stop = early_stop
        # [EXT] Hybrid masking: confidence margin above which we trust objective masking
        #       and skip the (expensive) subjective LLM judge.
        self.gate_tau = gate_tau

        self.debate_log = {}
    
    
    def _initial_round(self, prompts:List[str], idList:List) -> Tuple[List, List, List]:
        """The initial round of debate is performed in the CoT way."""
        print(f"\n\n>>>>>> The initial round of debate (Only CoT)\n")
        
        formatted_prompts = prompts_with_format(prompts, contextList=None, reasoning_mode="cot")
        
        agent_response_list = []    # num_agents x batch_size
        perplexity_list = []
        for _ in range(self.num_agents):
            responsesList, perplexityList = get_response_from_agent(self.agent, formatted_prompts, answer_process=True)
            agent_response_list.append(responsesList)
            perplexity_list.append(perplexityList)
        
        # log all results
        agent_masks = []
        for id, prompt, all_resps, all_ppls in zip(idList, formatted_prompts, list(zip(*agent_response_list)), list(zip(*perplexity_list))):
            agents = []
            answer_list = []
            mask = []
            for resp, ppl in zip(all_resps, all_ppls):
                agents.append({
                    "prompt": prompt,
                    "response": resp,
                    "perplexity": ppl
                })
                
                mask.append([])

                answer_list.append(resp["answer"])
            
            agent_masks.append(mask)
            flag, consensus_answer = if_reach_consensus(answer_list, self.dataset_2_process_fn)
            
            self.debate_log[id]["rounds"].append({
                "round": 1,
                "agents": agents,
                "common_answer": consensus_answer,
                "consensus": flag
            })
        return agent_response_list, perplexity_list, agent_masks
    
    
    def _debate_with_contexts(self, round:int,questionsList:List[str], contexts:List, idList:List[str]):
        print(f"\n\n>>>>>> The {round}th round of debate (MAD with Contexts)\n")
        formatted_prompts = prompts_with_format(questionsList, contexts, reasoning_mode="debate")
        assert len(formatted_prompts) == len(questionsList), "The number of formatted prompts should be the same as the number of questions"
        
        agent_response_list = []    # num_agents x batch_size
        perplexity_list = []
        for _ in range(self.num_agents):
            responsesList, perplexityList = get_response_from_agent(self.agent, formatted_prompts, answer_process=True)
            agent_response_list.append(responsesList)
            perplexity_list.append(perplexityList)
        
        common_answers, consensus_flags = [], []
        # log all results
        for id, prompt, all_resps, all_ppls in zip(idList, formatted_prompts, list(zip(*agent_response_list)), list(zip(*perplexity_list))):
            agents = []
            answer_list = []
            mask = []
            for resp, ppl in zip(all_resps, all_ppls):
                agents.append({
                    "prompt": prompt,
                    "response": resp,
                    "perplexity": ppl
                })
                mask.append([])
                answer_list.append(resp["answer"])

            flag, consensus_answer = if_reach_consensus(answer_list, self.dataset_2_process_fn)
            
            self.debate_log[id]["rounds"].append({
                "round": round,
                "agents": agents,
                "common_answer": consensus_answer,
                "consensus": flag
            })
            
            common_answers.append(consensus_answer)
            consensus_flags.append(flag)
    
        return agent_response_list, perplexity_list, common_answers, consensus_flags
    
    def __call__(self, prompts:Dict):
        
        idsList, questionsList, answersList = preprocess_data(prompts)
        for id, question in zip(idsList, questionsList):
            self.debate_log[id] = {
                "question": question,
                "rounds": []
            }
        
        # Per-question state (indexed by question position). Kept per question so that
        # questions can leave the debate early ([EXT] early stopping).
        n_q = len(questionsList)
        history = [[] for _ in range(n_q)]             # rounds x agents (responses)
        perplexity_history = [[] for _ in range(n_q)]  # NOTE: values are exp(mean logprob) = confidence
        mask_history = [[] for _ in range(n_q)]
        gate_history = [[] for _ in range(n_q)]        # [EXT] which masking route hybrid used
        preds = [None] * n_q
        consensus_flags = [False] * n_q
        stopped_at = [None] * n_q                      # [EXT] round at which a question stopped early

        # The first debate round
        initial_resps_list, initial_ppls_list, initial_masks = self._initial_round(questionsList, idsList)
        for q, (resps, ppls) in enumerate(zip(zip(*initial_resps_list), zip(*initial_ppls_list))):
            history[q].append(list(resps))
            perplexity_history[q].append(list(ppls))
            mask_history[q].append(initial_masks[q])
            consensus_flags[q], preds[q] = if_reach_consensus([r["answer"] for r in resps], self.dataset_2_process_fn)
            if self.early_stop and self._unanimous(resps):
                stopped_at[q] = 1

        # Later round of debate
        for round in range(1, self.max_round):
            active = [q for q in range(n_q) if stopped_at[q] is None]
            if self.early_stop:
                print(f">>>>>> [early stop] {n_q - len(active)}/{n_q} questions already unanimous; debating {len(active)}")
            if not active:
                break
            act_questions = [questionsList[q] for q in active]
            act_ids = [idsList[q] for q in active]
            act_ctx = [history[q][-1] for q in active]
            act_ppl = [perplexity_history[q][-1] for q in active]
            gates = [None] * len(active)

            if self.prune_strategy == "subjective":
                new_contexts, masks = self._subjective_prune(act_questions, act_ctx)
            elif self.prune_strategy == "objective":
                new_contexts, masks = self._objective_prune(act_ctx, act_ppl)
            elif self.prune_strategy == "hybrid":
                new_contexts, masks, gates = self._hybrid_prune(act_questions, act_ctx, act_ppl)
            elif self.prune_strategy == "naive":
                new_contexts = act_ctx
                masks = [[True] * self.num_agents for _ in active]
            else:
                raise ValueError(f"Invalid prune strategy: {self.prune_strategy}")

            resps_list, ppls_list, common_answers, round_flags = self._debate_with_contexts(round+1, act_questions, new_contexts, act_ids)
            for j, q in enumerate(active):
                resps = [resps_list[a][j] for a in range(self.num_agents)]
                history[q].append(resps)
                perplexity_history[q].append([ppls_list[a][j] for a in range(self.num_agents)])
                mask_history[q].append(masks[j])
                gate_history[q].append(gates[j])
                preds[q], consensus_flags[q] = common_answers[j], round_flags[j]
                if self.early_stop and self._unanimous(resps):
                    stopped_at[q] = round + 1

        final_results = []
        for q in range(n_q):
            final_results.append({
                "id": idsList[q],
                "question": questionsList[q],
                "pred": preds[q],
                "ground_truth": answersList[q],
                "debate_history": history[q],
                "consensus": consensus_flags[q],
                "mask_history": mask_history[q],
                "perplexity_history": perplexity_history[q],
                "gate_history": gate_history[q],
                "stopped_at_round": stopped_at[q],
                "num_rounds_run": len(history[q]),
            })
        return final_results

    def _unanimous(self, resps) -> bool:
        """[EXT] True if every agent produced the same (non-empty) final answer."""
        answers = [self.dataset_2_process_fn(r["answer"]) for r in resps]
        return answers[0] not in (None, "") and all(a == answers[0] for a in answers)

    def _hybrid_prune(self, questionList:List[str], contextList:List[List], confList:List[List[float]]):
        """[EXT] Confidence-gated hybrid of objective and subjective masking.

        For each question, look at the confidence (exp(mean logprob)) of its memories.
        If the top memory beats the runner-up by at least `gate_tau`, the model is clearly
        confident -> use cheap objective masking (keep only the top memory).
        Otherwise the confidence signal is ambiguous -> ask the LLM judge (subjective masking),
        batched over all ambiguous questions in a single generate call.
        gate_tau = 0 -> always objective; gate_tau = 1 -> always subjective.
        """
        n = len(questionList)
        new_contexts, masks, gates = [None] * n, [None] * n, [None] * n
        uncertain = []
        for i, (ctxs, confs) in enumerate(zip(contextList, confList)):
            ranked = sorted(confs, reverse=True)
            margin = ranked[0] - ranked[1] if len(ranked) > 1 else float("inf")
            if margin >= self.gate_tau:
                top = int(np.argmax(confs))
                masks[i] = [k == top for k in range(len(ctxs))]
                new_contexts[i] = [ctxs[top]]
                gates[i] = {"route": "objective", "margin": margin}
            else:
                uncertain.append(i)
                gates[i] = {"route": "subjective", "margin": margin}

        print(f">>>>>> [hybrid] objective: {n - len(uncertain)}, subjective (LLM judge): {len(uncertain)}")
        if uncertain:
            judge_prompts, owners = [], []
            for i in uncertain:
                for k, ctx in enumerate(contextList[i]):
                    judge_prompts.append(PRUNE_PROMPT.format(question=questionList[i], solution=ctx))
                    owners.append((i, k))
            responses, _ = get_response_from_agent(self.agent, judge_prompts, answer_process=False)
            keep = {i: [False] * len(contextList[i]) for i in uncertain}
            for (i, k), resp in zip(owners, responses):
                opinion = normalize_answer(extract_with_label(resp, "label"))
                keep[i][k] = opinion == "yes" or (opinion != "no" and not self.strict)
            for i in uncertain:
                masks[i] = keep[i]
                new_contexts[i] = [c for c, m in zip(contextList[i], keep[i]) if m]
        return new_contexts, masks, gates

    def _subjective_prune(self, questionList:List[str], contextList:List[List[str]]) -> List[str]:

        def merge_context_prompts(question:str,ctxList:List[str]) -> List[str]:
            merged_ctx_list = [PRUNE_PROMPT.format(question=question, solution=ctx) for ctx in ctxList]
            return merged_ctx_list
        
        new_contexts = []
        masks = []
        print(f">>>>>> Performing Memory Masking via Subjective Pruning...")
        for question, contexts in zip(questionList, contextList):
            cur_selected_contexts = []
            cur_mask = []
            memory_mask_prompts = merge_context_prompts(question, contexts)
            responses, _ = get_response_from_agent(self.agent, memory_mask_prompts, answer_process=False)
            for resp, context in zip(responses, contexts):
                opinion = normalize_answer(extract_with_label(resp, "label"))
                if opinion == "yes":
                    cur_selected_contexts.append(context)
                    cur_mask.append(True)
                elif opinion == "no":
                    cur_mask.append(False)
                    continue
                else:
                    if self.strict:
                        cur_mask.append(False)
                        continue
                    else:
                        cur_selected_contexts.append(context)
                        cur_mask.append(True)
            
            new_contexts.append(cur_selected_contexts)
            masks.append(cur_mask)
        return new_contexts, masks
    
    def _objective_prune(self, contextList:List[List[str]], perplexity_contexts:List) -> List[str]:
        new_contexts = []
        masks = []
        
        for ctxList, pplList in zip(contextList, perplexity_contexts):
            cur_selected_contexts = []
            sorted_ppl_list = sorted(pplList, reverse=True)
            threshold = sorted_ppl_list[len(pplList)//2]
            cur_masks = [ppl > threshold for ppl in pplList]
            for ctx, mask in zip(ctxList, cur_masks):
                if mask:
                    cur_selected_contexts.append(ctx)
                else:
                    continue
            masks.append(cur_masks)
            new_contexts.append(cur_selected_contexts)
        return new_contexts, masks

    def get_summary(self):
        return self.agent.get_token_usage_summary()

    def save_debate_log(self, filename:str):
        import os
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(self.debate_log, f, ensure_ascii=False, indent=2)


class SparseMultiAgentDebate:
    
    def __init__(self, agent:LanguageModel, dataset_name:str, num_agents:int=6, max_round:int=2) -> None:
        self.agent = agent
        self.num_agents = num_agents
        self.max_round = max_round
        self.dataset_2_process_fn = dataset_2_process_fn(dataset_name)
        
        self.debate_log = {}
    
    
    def _initial_round(self, prompts:List[str], idList:List) -> Tuple[List, List, List]:
        """The initial round of debate is performed in the CoT way."""
        print(f"\n\n>>>>>> The initial round of debate (Only CoT)\n")
        
        formatted_prompts = prompts_with_format(prompts, contextList=None, reasoning_mode="cot")
        
        agent_response_list = []    # num_agents x batch_size
        for _ in range(self.num_agents):
            responsesList, _ = get_response_from_agent(self.agent, formatted_prompts, answer_process=True)
            agent_response_list.append(responsesList)
        
        # log all results
        for id, prompt, all_resps in zip(idList, formatted_prompts, list(zip(*agent_response_list))):
            agents = []
            answer_list = []
            for resp in all_resps:
                agents.append({
                    "prompt": prompt,
                    "response": resp,
                })

                answer_list.append(resp["answer"])
            
            flag, consensus_answer = if_reach_consensus(answer_list, self.dataset_2_process_fn)
            
            self.debate_log[id]["rounds"].append({
                "round": 1,
                "agents": agents,
                "common_answer": consensus_answer,
                "consensus": flag
            })
        return agent_response_list
    
    
    def _debate_with_contexts(self, round:int,questionsList:List[str], contexts:List, idList:List[str]):
        print(f"\n\n>>>>>> The {round}th round of debate (Sparse MAD)\n")
        #formatted_prompts = prompts_with_format(questionsList, contexts, reasoning_mode="debate")
        #assert len(formatted_prompts) == len(questionsList), "The number of formatted prompts should be the same as the number of questions"
        
        agent_response_list = []    # num_agents x batch_size
        for idx in range(self.num_agents):
            context_idx = [(idx - 1) % self.num_agents, (idx + 1) % self.num_agents]
            selected_contexts = [[all_ctx[ctx_idx] for ctx_idx in context_idx] for all_ctx in contexts]
            formatted_prompts = prompts_with_format(questionsList, selected_contexts, reasoning_mode="debate")
            assert len(formatted_prompts) == len(questionsList), "The number of formatted prompts should be the same as the number of questions"
            responsesList, _ = get_response_from_agent(self.agent, formatted_prompts, answer_process=True)
            agent_response_list.append(responsesList)
        
        common_answers, consensus_flags = [], []
        # log all results
        for id, prompt, all_resps in zip(idList, formatted_prompts, list(zip(*agent_response_list))):
            agents = []
            answer_list = []
            for resp in all_resps:
                agents.append({
                    "prompt": prompt,
                    "response": resp,
                })
                answer_list.append(resp["answer"])

            flag, consensus_answer = if_reach_consensus(answer_list, self.dataset_2_process_fn)
            
            self.debate_log[id]["rounds"].append({
                "round": round,
                "agents": agents,
                "common_answer": consensus_answer,
                "consensus": flag
            })
            
            common_answers.append(consensus_answer)
            consensus_flags.append(flag)
    
        return agent_response_list, common_answers, consensus_flags
    
    def __call__(self, prompts:Dict):
        
        idsList, questionsList, answersList = preprocess_data(prompts)
        for id, question in zip(idsList, questionsList):
            self.debate_log[id] = {
                "question": question,
                "rounds": []
            }
        
        history = []
        
        # The first debate round
        initial_resps_list = self._initial_round(questionsList, idsList)
        contexts = [list(item) for item in zip(*initial_resps_list)]
        history.append(contexts)
        
        # Later round of debate
        for round in range(1, self.max_round):
            new_contexts = history[-1]
            resps_list, common_answers, consensus_flags = self._debate_with_contexts(round+1, questionsList, new_contexts, idsList)
            contexts = [list(item) for item in zip(*resps_list)]
            history.append(contexts)

        final_results = []
        for id, quetion, pred, ground_truth, debate_history, consensus_flag in zip(idsList, questionsList, common_answers, answersList, list(zip(*history)), consensus_flags):
            final_results.append({
                "id": id,
                "question": quetion,
                "pred": pred,
                "ground_truth": ground_truth,
                "debate_history": debate_history,
                "consensus": consensus_flag,
            })
        return final_results

    def get_summary(self):
        return self.agent.get_token_usage_summary()

    def save_debate_log(self, filename:str):
        import os
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(self.debate_log, f, ensure_ascii=False, indent=2)


class ChainOfThought:
    
    def __init__(self, agent:LanguageModel, dataset_name:str, num_reasoning_paths:int, seed:int=42, self_consistency:bool=False):
        self.agent = agent
        self.dataset_name = dataset_name
        self.num_reasoning_paths = num_reasoning_paths
        self.self_consistency = self_consistency
        self.process_fn = dataset_2_process_fn(dataset_name)
        
        self.cot_log = None
    
    def __call__(self, prompts:Dict):
        idsList, questionsList, answersList = preprocess_data(prompts)
        
        formatted_prompts = prompts_with_format(questionsList, reasoning_mode="cot")
        final_results = []
        if self.self_consistency:
            reasoning_paths = []
            perplexities = []
            
            for idx, prompt in enumerate(formatted_prompts):
                sc_prompts = [prompt] * self.num_reasoning_paths
                response_list, perplexity_list = get_response_from_agent(self.agent, sc_prompts, answer_process=True)
                
                all_answers = [response["answer"] for response in response_list]
                flag, consensus_answer = if_reach_consensus(all_answers, self.process_fn)
                
                final_results.append({
                    "id": idsList[idx],
                    "question": questionsList[idx],
                    "pred": consensus_answer,
                    "ground_truth": answersList[idx],
                    "response": response_list,
                    "reasoning_paths": reasoning_paths,
                    "perplexities": perplexity_list,
                })
        else:
            responses, perplexities = get_response_from_agent(self.agent, formatted_prompts, answer_process=True)
            
            for id, question, response, perplexity, answer in zip(idsList, questionsList, responses, perplexities, answersList):
                final_results.append({
                    "id": id,
                    "question": question,
                    "pred": self.process_fn(response["answer"]),
                    "ground_truth": answer,
                    "response": response,
                    "perplexity": perplexity,
                })
        self.cot_log = final_results
        return final_results, self.self_consistency
    
    def get_summary(self):
        return self.agent.get_token_usage_summary()
    
    def save_cot_log(self, filename:str):
        import os
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(self.cot_log, f, ensure_ascii=False, indent=2)


def preprocess_data(prompts:Dict):
    ids = []
    questions = []
    answers = []
    for p in prompts:
        ids.append(p["id"])
        questions.append(p["query"])
        answers.append(p["answer"])
    return ids, questions, answers


def prompts_with_format(promptList:List[str], contextList:List[str]=None, reasoning_mode:str="cot") -> List[str]:
    """reasoning_mode: naive, cot, debate"""
    updated_prompts = []
    # if contextList is not provided, use cot mode
    if reasoning_mode == "debate" and (contextList is None or len(contextList) == 0):
        reasoning_mode = "cot"
    
    for idx, prompt in enumerate(promptList):
        if reasoning_mode == "cot" or contextList is None or len(contextList[idx]) == 0:
            new_prompt = f"{prompt}\n{COT_PROMPT}"
        elif reasoning_mode == "debate":
            assert contextList is not None and len(contextList[idx]) > 0, "Context list is required for debate mode"
            new_prompt = DEBATE_PROMPT.format(question=prompt, context="\n".join(str(ctx) for ctx in contextList[idx]))
        else:
            raise ValueError(f"Invalid reasoning mode: {reasoning_mode}")
        
        new_prompt = new_prompt + f"\n\n### Response format (MUST be strictly followed) (DO NOT include any other formats except for the given XML format): \n<think>YOUR THINKING HERE</think>\n<answer>YOUR FINAL ANSWER ONLY, NO OTHER TEXT</answer>."
        
        updated_prompts.append(new_prompt)
    return updated_prompts


def get_response_from_agent(agent:LanguageModel, prompts:List[str], answer_process:bool=True):
    resultsDict = agent(prompts, answer_process=answer_process)
    return resultsDict["results"], resultsDict["perplexities"]