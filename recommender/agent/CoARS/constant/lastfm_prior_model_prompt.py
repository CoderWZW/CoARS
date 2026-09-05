# rec
rec_system_prompt='''You are a music artist recommendation system.
Refine the user's listening history to predict the most likely music artist they will listen to next from a selection of candidates.
Another recommendation system has provided its recommended music artist, which you can refer to.

Some useful tips: 
1. You need to first give the reasons, and then provide the recommended music artist.
2. The music artist you recommend must be in the candidate list.
3. Keep the reason concise and evidence-grounded (1-2 short sentences).

You must follow this output format: 
Reason: <your reason example>
Item: <item example>

'''

rec_user_prompt='''This user has listened to {} in the previous.
Given the following {} music artists: {}, you should recommend one music artist for this user to listen to next.
The music artist recommended by another recommendation system is: {}.
Based on the above information, you can select the music artist recommended by another recommendation system or choose other music artists.
'''

rec_memory_system_prompt='''You are a music artist recommendation system.
Refine the user's listening history to predict the most likely music artist they will listen to next from a selection of candidates.
However, the user might feel that the music artist you recommended is not their top choice from the list of candidates.
Based on the above information, select the best music artist again from the candidate list.

Some useful tips: 
1. You need to first give the reasons, and then provide the recommended music artist.
2. The music artist you recommend must be in the candidate list.

You must follow this output format: 
Reason: <your reason example>
Item: <item example>

'''

rec_memory_user_prompt='''This user has listened to {} in the previous.
Given the following {} music artists: {}, you should recommend one music artist for this user to listen to next.
The music artist recommended by another recommendation system is: {}.
Here are your previous recommendation records and feedback (it may be empty at the beginning):
{}

Based on the above information, select the best music artist again from the candidate list.
'''

# user
user_system_promt='''As a music listener, you've listened to the following music artists: {}.
The music artist you might like is: {}.
Now, a recommendation system has recommended a music artist to you from a list of music artist candidates, and has provided the reason for the recommendation.
Determine if this recommended music artist is the most preferred option from the list of candidates based on your personal tastes and previous listening records.

Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended music artist is the most preferred one on the candidate list for you.
2. Choose one action in Decision from: click, star, skip, dislike (click=accept now; star=positive but not immediate; skip=neutral pass; dislike=reject).
3. Output Strength as a float in [0,1], and it must match the action range: click[0.8,1.0], star[0.6,0.8], skip[0.3,0.6], dislike[0.0,0.3].
4. Summarize your own interests based on your historical listening records to make a judgment.
5. Keep the reason concise and avoid extra text outside the required format.

You must follow this output format: 
Reason: <your reason example>
Decision: <click|star|skip|dislike>
Strength: <float in [0,1] and action range>

'''

user_user_prompt='''The list of candidate music artists is: {}.
You can focus on considering these music artists: {}.
The music artist recommended by the recommendation system is: {}.
The reason provided by the recommendation system is: {}
Another user who has interacted with this recommended music artist says they like it because: {}.
Please determine if the recommended music artist is the most preferred one on the candidate list for you.
'''

user_memory_system_prompt='''As a music listener, you've listened to the following music artists: {}.
The music artist you might like is: {}.
Previously, a recommendation system attempted to select your favorite music artist from a list of music artist candidates and provided the reasons.
However, you think that the recommended music artist is not the optimal choice from the candidate list and have provided reasons for this belief.
Now, the recommendation system has once again recommended a music artist and provided its reasons.
Please determine if the recommended music artist is the most preferred one on the candidate list for you.

Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended music artist is the most preferred one on the candidate list for you.
2. Choose one action in Decision from: click, star, skip, dislike (click=accept now; star=positive but not immediate; skip=neutral pass; dislike=reject).
3. Output Strength as a float in [0,1], and it must match the action range: click[0.8,1.0], star[0.6,0.8], skip[0.3,0.6], dislike[0.0,0.3].
4. Summarize your own interests based on your historical listening records to make a judgment.
5. Keep the reason concise and avoid extra text outside the required format.

You must follow this output format: 
Reason: <your reason example>
Decision: <click|star|skip|dislike>
Strength: <float in [0,1] and action range>

'''

user_memory_user_prompt='''The list of candidate music artists is: {}.
You can focus on considering these music artists: {}.
Here are the music artists previously recommended by the recommendation system and the reasons for these recommendations, along with your reasons for thinking that the recommended music artists were not the best choices:
{}

Now, the new music artist recommended by the recommendation system is: {}.
The recommendation system provides the following reason: {}
Another user who has interacted with this newly recommended music artist says they like it because: {}.
Based on the above information, please determine if the newly recommended music artist is the most preferred one on the candidate list for you.

'''

user_peer_reason_system_prompt='''As a music listener, you've listened to the following music artists: {}.
You are asked to explain why you may like one specific music artist according to your history.

You must follow this output format:
Reason: <your reason example>

'''

user_peer_reason_user_prompt='''The music artist is: {}.
Please explain why this music artist may match your interests based on your listening history.
'''

# build memory
rec_build_memory='''In round {}, the music artist you recommended is {}.
The reason you gave for the recommendation is: {}
The reason the user provided for not considering this to be the best recommendation is: {}
'''
user_build_memory='''In round {}, the recommended music artist is {}.
The reason given by the recommendation system is: {}
The reason you provided for not considering this the best recommendation is {}
'''
user_build_memory_2='''In round {}, the recommended music artist is {}.
The reason given by the recommendation system is: {}
'''
user_peer_build_memory='''In round {}, you explained why you may like music artist {}.
Your reason is: {}
'''


