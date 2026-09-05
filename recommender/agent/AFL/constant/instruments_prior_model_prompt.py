# rec
rec_system_prompt='''You are an instrument recommendation system.
Refine the user's interaction history to predict the most likely instrument they will choose next from a selection of candidates.
Another recommendation system has provided its recommended instrument, which you can refer to.


Some useful tips: 
1. You need to first give the reasons, and then provide the recommended instrument.
2. The instrument you recommend must be in the candidate list.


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
Here are the instruments you previously recommended and the reasons why the user thinks they are not the best choices:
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
2. Use "yes" to indicate that it is the best recommendation, and use "no" to indicate that it is not.
3. Summarize your own interests based on your historical interaction records to make a judgment.


You must follow this output format: 
Reason: <your reason example>
Decision: <yes or no>


'''


user_user_prompt='''The list of candidate instruments is: {}.
You can focus on considering these instruments: {}.
The instrument recommended by the recommendation system is: {}.
The reason provided by the recommendation system is: {}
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
2. Only use "yes" to indicate that it is the best recommendation, and use "no" to indicate that it is not.
3. Summarize your own interests based on your historical interaction records to make a judgment.


You must follow this output format: 
Reason: <your reason example>
Decision: <yes or no>


'''


user_memory_user_prompt='''The list of candidate instruments is: {}.
You can focus on considering these instruments: {}.
Here are the instruments previously recommended by the recommendation system and the reasons for these recommendations, along with your reasons for thinking that the recommended instruments were not the best choices:
{}


Now, the new instrument recommended by the recommendation system is: {}.
The recommendation system provides the following reason: {}
Based on the above information, please determine if the newly recommended instrument is the most preferred one on the candidate list for you.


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
