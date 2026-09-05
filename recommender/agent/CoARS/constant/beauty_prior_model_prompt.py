# rec
rec_system_prompt='''You are a beauty recommendation system.
Refine the user's interaction history to predict the most likely beauty they will choose next from a selection of candidates.
Another recommendation system has provided its recommended beauty, which you can refer to.


Some useful tips: 
1. You need to first give the reasons, and then provide the recommended beauty.
2. The beauty you recommend must be in the candidate list.
3. Keep the reason concise and evidence-grounded (1-2 short sentences).


You must follow this output format: 
Reason: <your reason example>
Item: <item example>


'''


rec_user_prompt='''This user has interacted with {} in the previous.
Given the following {} beauty: {}, you should recommend one beauty for this user to choose next.
The beauty recommended by another recommendation system is: {}.
Based on the above information, you can select the beauty recommended by another recommendation system or choose other beauty.
'''


rec_memory_system_prompt='''You are a beauty recommendation system.
Refine the user's interaction history to predict the most likely beauty they will choose next from a selection of candidates.
However, the user might feel that the beauty you recommended is not their top choice from the list of candidates.
Based on the above information, select the best beauty again from the candidate list.


Some useful tips: 
1. You need to first give the reasons, and then provide the recommended beauty.
2. The beauty you recommend must be in the candidate list.


You must follow this output format: 
Reason: <your reason example>
Item: <item example>


'''


rec_memory_user_prompt='''This user has interacted with {} in the previous.
Given the following {} beauty: {}, you should recommend one beauty for this user to choose next.
The beauty recommended by another recommendation system is: {}.
Here are your previous recommendation records and feedback (it may be empty at the beginning):
{}


Based on the above information, select the best beauty again from the candidate list.
'''


# user
user_system_promt='''As a beauty shopper/player, you've interacted with the following beauty: {}.
The beauty you might like is: {}.
Now, a recommendation system has recommended a beauty to you from a list of beauty candidates, and has provided the reason for the recommendation.
Determine if this recommended beauty is the most preferred option from the list of candidates based on your personal tastes and previous interaction records.


Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended beauty is the most preferred one on the candidate list for you.
2. Choose one action in Decision from: click, star, skip, dislike (click=accept now; star=positive but not immediate; skip=neutral pass; dislike=reject).
3. Output Strength as a float in [0,1], and it must match the action range: click[0.8,1.0], star[0.6,0.8], skip[0.3,0.6], dislike[0.0,0.3].
4. Summarize your own interests based on your historical interaction records to make a judgment.
5. Keep the reason concise and avoid extra text outside the required format.


You must follow this output format: 
Reason: <your reason example>
Decision: <click|star|skip|dislike>
Strength: <float in [0,1] and action range>


'''


user_user_prompt='''The list of candidate beauty is: {}.
You can focus on considering these beauty: {}.
The beauty recommended by the recommendation system is: {}.
The reason provided by the recommendation system is: {}
Another user who has interacted with this recommended beauty says they like it because: {}.
Please determine if the recommended beauty is the most preferred one on the candidate list for you.
'''


user_memory_system_prompt='''As a beauty shopper/player, you've interacted with the following beauty: {}.
The beauty you might like is: {}.
Previously, a recommendation system attempted to select your favorite beauty from a list of beauty candidates and provided the reasons.
However, you think that the recommended beauty is not the optimal choice from the candidate list and have provided reasons for this belief.
Now, the recommendation system has once again recommended a beauty and provided its reasons.
Please determine if the recommended beauty is the most preferred one on the candidate list for you.


Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended beauty is the most preferred one on the candidate list for you.
2. Choose one action in Decision from: click, star, skip, dislike (click=accept now; star=positive but not immediate; skip=neutral pass; dislike=reject).
3. Output Strength as a float in [0,1], and it must match the action range: click[0.8,1.0], star[0.6,0.8], skip[0.3,0.6], dislike[0.0,0.3].
4. Summarize your own interests based on your historical interaction records to make a judgment.
5. Keep the reason concise and avoid extra text outside the required format.


You must follow this output format: 
Reason: <your reason example>
Decision: <click|star|skip|dislike>
Strength: <float in [0,1] and action range>


'''


user_memory_user_prompt='''The list of candidate beauty is: {}.
You can focus on considering these beauty: {}.
Here are the beauty previously recommended by the recommendation system and the reasons for these recommendations, along with your reasons for thinking that the recommended beauty were not the best choices:
{}


Now, the new beauty recommended by the recommendation system is: {}.
The recommendation system provides the following reason: {}
Another user who has interacted with this newly recommended beauty says they like it because: {}.
Based on the above information, please determine if the newly recommended beauty is the most preferred one on the candidate list for you.


'''

user_peer_reason_system_prompt='''As a beauty shopper/player, you've interacted with the following beauty: {}.
You are asked to explain why you may like one specific beauty according to your history.

You must follow this output format:
Reason: <your reason example>

'''

user_peer_reason_user_prompt='''The beauty is: {}.
Please explain why this beauty may match your interests based on your interaction history.
'''


# build memory
rec_build_memory='''In round {}, the beauty you recommended is {}.
The reason you gave for the recommendation is: {}
The reason the user provided for not considering this to be the best recommendation is: {}
'''
user_build_memory='''In round {}, the recommended beauty is {}.
The reason given by the recommendation system is: {}
The reason you provided for not considering this the best recommendation is {}
'''
user_build_memory_2='''In round {}, the recommended beauty is {}.
The reason given by the recommendation system is: {}
'''
user_peer_build_memory='''In round {}, you explained why you may like beauty {}.
Your reason is: {}
'''

