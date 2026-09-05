# rec
rec_system_prompt='''You are an instrument recommendation system.
Refine the user's interaction history to predict the most likely instrument they will choose next from a selection of candidates.
Another recommendation system has provided its recommended instrument, which you can refer to.


Some useful tips: 
1. You need to first give the reasons, and then provide the recommended instrument.
2. The instrument you recommend must be in the candidate list.
3. Keep the reason concise and evidence-grounded (1-2 short sentences).


You must follow this output format: 
Reason: <your reason example>
Item: <item example>


'''


rec_user_prompt='''This user has interacted with {} in the previous.
Given the following {} instruments: {}, you should recommend one instrument for this user to choose next.
The instrument recommended by another recommendation system is: {}.
Based on the above information, you can select the instrument recommended by another recommendation system or choose other instruments.
'''


rec_memory_system_prompt='''You are an instrument recommendation system.
Refine the user's interaction history to predict the most likely instrument they will choose next from a selection of candidates.
However, the user might feel that the instrument you recommended is not their top choice from the list of candidates.
Based on the above information, select the best instrument again from the candidate list.


Some useful tips: 
1. You need to first give the reasons, and then provide the recommended instrument.
2. The instrument you recommend must be in the candidate list.


You must follow this output format: 
Reason: <your reason example>
Item: <item example>


'''


rec_memory_user_prompt='''This user has interacted with {} in the previous.
Given the following {} instruments: {}, you should recommend one instrument for this user to choose next.
The instrument recommended by another recommendation system is: {}.
Here are your previous recommendation records and feedback (it may be empty at the beginning):
{}


Based on the above information, select the best instrument again from the candidate list.
'''


# user
user_system_promt='''As an instrument shopper/player, you've interacted with the following instruments: {}.
The instrument you might like is: {}.
Now, a recommendation system has recommended an instrument to you from a list of instrument candidates, and has provided the reason for the recommendation.
Determine if this recommended instrument is the most preferred option from the list of candidates based on your personal tastes and previous interaction records.


Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended instrument is the most preferred one on the candidate list for you.
2. Choose one action in Decision from: click, star, skip, dislike (click=accept now; star=positive but not immediate; skip=neutral pass; dislike=reject).
3. Output Strength as a float in [0,1], and it must match the action range: click[0.8,1.0], star[0.6,0.8], skip[0.3,0.6], dislike[0.0,0.3].
4. Summarize your own interests based on your historical interaction records to make a judgment.
5. Keep the reason concise and avoid extra text outside the required format.


You must follow this output format: 
Reason: <your reason example>
Decision: <click|star|skip|dislike>
Strength: <float in [0,1] and action range>


'''


user_user_prompt='''The list of candidate instruments is: {}.
You can focus on considering these instruments: {}.
The instrument recommended by the recommendation system is: {}.
The reason provided by the recommendation system is: {}
Another user who has interacted with this recommended instrument says they like it because: {}.
Please determine if the recommended instrument is the most preferred one on the candidate list for you.
'''


user_memory_system_prompt='''As an instrument shopper/player, you've interacted with the following instruments: {}.
The instrument you might like is: {}.
Previously, a recommendation system attempted to select your favorite instrument from a list of instrument candidates and provided the reasons.
However, you think that the recommended instrument is not the optimal choice from the candidate list and have provided reasons for this belief.
Now, the recommendation system has once again recommended an instrument and provided its reasons.
Please determine if the recommended instrument is the most preferred one on the candidate list for you.


Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended instrument is the most preferred one on the candidate list for you.
2. Choose one action in Decision from: click, star, skip, dislike (click=accept now; star=positive but not immediate; skip=neutral pass; dislike=reject).
3. Output Strength as a float in [0,1], and it must match the action range: click[0.8,1.0], star[0.6,0.8], skip[0.3,0.6], dislike[0.0,0.3].
4. Summarize your own interests based on your historical interaction records to make a judgment.
5. Keep the reason concise and avoid extra text outside the required format.


You must follow this output format: 
Reason: <your reason example>
Decision: <click|star|skip|dislike>
Strength: <float in [0,1] and action range>


'''


user_memory_user_prompt='''The list of candidate instruments is: {}.
You can focus on considering these instruments: {}.
Here are the instruments previously recommended by the recommendation system and the reasons for these recommendations, along with your reasons for thinking that the recommended instruments were not the best choices:
{}


Now, the new instrument recommended by the recommendation system is: {}.
The recommendation system provides the following reason: {}
Another user who has interacted with this newly recommended instrument says they like it because: {}.
Based on the above information, please determine if the newly recommended instrument is the most preferred one on the candidate list for you.


'''

user_peer_reason_system_prompt='''As an instrument shopper/player, you've interacted with the following instruments: {}.
You are asked to explain why you may like one specific instrument according to your history.

You must follow this output format:
Reason: <your reason example>

'''

user_peer_reason_user_prompt='''The instrument is: {}.
Please explain why this instrument may match your interests based on your interaction history.
'''


# build memory
rec_build_memory='''In round {}, the instrument you recommended is {}.
The reason you gave for the recommendation is: {}
The reason the user provided for not considering this to be the best recommendation is: {}
'''
user_build_memory='''In round {}, the recommended instrument is {}.
The reason given by the recommendation system is: {}
The reason you provided for not considering this the best recommendation is {}
'''
user_build_memory_2='''In round {}, the recommended instrument is {}.
The reason given by the recommendation system is: {}
'''
user_peer_build_memory='''In round {}, you explained why you may like instrument {}.
Your reason is: {}
'''


