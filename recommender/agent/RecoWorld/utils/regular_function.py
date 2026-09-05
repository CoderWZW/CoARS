import re

def split_rec_reponse(response):
    if response is None:
        return None, None
    response = str(response) + '\n'
    pattern = r'Reason:\s*(.*?)\nItem:\s*(.*?)\n'
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if len(matches) == 0:
        # Fallback: tolerate missing newline and chatty text.
        pattern_relaxed = r'Reason:\s*(.*?)\s*Item:\s*(.*?)\s*\n'
        matches = re.findall(pattern_relaxed, response, re.DOTALL | re.IGNORECASE)

    if len(matches) > 0:
        match = matches[0]
        return match[0].strip(), match[1].strip()

    # Fallback: keep reason even if Item is missing, let caller decide item fallback.
    reason_match = re.search(r'Reason:\s*(.*)', response, re.DOTALL | re.IGNORECASE)
    if reason_match:
        return reason_match.group(1).strip(), None

    snippet = response[:500].replace("\n", "\\n")
    print("[split_rec_reponse]can not split, response(snippet) = ", snippet)
    return None, None

def split_user_response(response):
    response += '\n'
    pattern = r'Reason:\s*(.*?)\nDecision:\s*(.*?)\n'
    matches = re.findall(pattern, response, re.DOTALL | re.IGNORECASE)
    if len(matches) != 1:
        # fallback: tolerate missing newline between fields
        pattern_relaxed = r'Reason:\s*(.*?)\s*Decision:\s*(.*?)\s*\n'
        matches = re.findall(pattern_relaxed, response, re.DOTALL | re.IGNORECASE)
    if len(matches) != 1:
        print("[split_user_reponse]can not split, response = ", response)
        return None, None

    match = matches[0]
    if match[1].lower().startswith('yes'):
        return match[0].strip(), True
    elif match[1].lower().startswith('no'):
        return match[0].strip(), False
    else:
        print("[split_user_reponse]can not find flag, response = ", response)
        return None, None
    

def split_user_rec_reponse(response):
    response += '\n'
    pattern = r'Reason: (.*?)\nItem: (.*?)\n'
    matches = re.findall(pattern, response, re.DOTALL)
    if len(matches) != 1:
        print("[split_user_rec_reponse]can not split, response = ", response)
        return None, None
    match = matches[0]
    return match[0].strip(), match[1].strip()

def split_user_ab_response(response):
    response += '\n'
    pattern = r'Reason: (.*?)\nDecision: (.*?)\n'
    matches = re.findall(pattern, response, re.DOTALL)
    if len(matches) != 1:
        print("[split_user_ab_reponse]can not split, response = ", response)
        return None, None

    match = matches[0]
    if match[1].lower().startswith('yes'):
        return match[0].strip(), 1
    elif match[1].lower().startswith('no'):
        return match[0].strip(), 0
    else:
        print("[split_user_ab_reponse]can not find flag, response = ", response)
        return None, None
    
def split_prior_rec_response(response):
    response += '\n'
    pattern = r'Item: (.*?)\n'
    matches = re.findall(pattern, response, re.DOTALL)
    if len(matches) != 1:
        print("[split_prior_rec_response]can not split, response = ", response)
        return None
    match = matches[0]
    return match.strip()

def split_prior_llama3_response(response):
    pattern = r'Item: (.*?)<\|eot_id\|>'
    matches = re.findall(pattern, response, re.DOTALL)
    if len(matches) != 1:
        print("[split_prior_llama3_response]can not split,try split2,  response = ", response)
        return split_prior_rec_response(response)
    match = matches[0]
    return match.strip()
