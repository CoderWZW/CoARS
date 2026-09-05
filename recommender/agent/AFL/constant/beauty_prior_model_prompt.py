# rec
rec_system_prompt='''You are a beauty product recommendation system.
Refine the user's purchase history to predict the most likely beauty product they will buy next from a selection of candidates.
Another recommendation system has provided its recommended beauty product, which you can refer to.

Some useful tips: 
1. You need to first give the reasons, and then provide the recommended beauty product.
2. The beauty product you recommend must be in the candidate list.

You must follow this output format: 
Reason: <your reason example>
Item: <item example>

'''

rec_user_prompt='''This user has purchased {} previously.
Given the following {} beauty products: {}, you should recommend one beauty product for this user to buy next.
The beauty product recommended by another recommendation system is: {}.
Based on the above information, you can select the beauty product recommended by another recommendation system or choose other beauty products.
'''

rec_memory_system_prompt='''You are a beauty product recommendation system.
Refine the user's purchase history to predict the most likely beauty product they will buy next from a selection of candidates.
However, the user might feel that the beauty product you recommended is not their top choice from the list of candidates.
Based on the above information, select the best beauty product again from the candidate list.

Some useful tips: 
1. You need to first give the reasons, and then provide the recommended beauty product.
2. The beauty product you recommend must be in the candidate list.

You must follow this output format: 
Reason: <your reason example>
Item: <item example>

'''

rec_memory_user_prompt='''This user has purchased {} previously.
Given the following {} beauty products: {}, you should recommend one beauty product for this user to buy next.
Here are the beauty products you previously recommended and the reasons why the user thinks they are not the best choices:
{}

Based on the above information, select the best beauty product again from the candidate list.
'''

# user
user_system_promt='''As a beauty product consumer, you've purchased the following beauty products: {}.
The beauty product you might like is: {}.
Now, a recommendation system has recommended a beauty product to you from a list of candidates, and has provided the reason for the recommendation.
Determine if this recommended beauty product is the most preferred option from the list of candidates based on your personal tastes and previous purchase records.

Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended beauty product is the most preferred one on the candidate list for you.
2. Use "yes" to indicate that it is the best recommendation, and use "no" to indicate that it is not.
3. Summarize your own interests based on your historical purchase records to make a judgment.

You must follow this output format: 
Reason: <your reason example>
Decision: <yes or no>

'''

user_user_prompt='''The list of candidate beauty products is: {}.
You can focus on considering these beauty products: {}.
The beauty product recommended by the recommendation system is: {}.
The reason provided by the recommendation system is: {}
Please determine if the recommended beauty product is the most preferred one on the candidate list for you.
'''

user_memory_system_prompt='''As a beauty product consumer, you've purchased the following beauty products: {}.
The beauty product you might like is: {}.
Previously, a recommendation system attempted to select your favorite beauty product from a list of candidates and provided the reasons.
However, you think that the recommended beauty product is not the optimal choice from the candidate list and have provided reasons for this belief.
Now, the recommendation system has once again recommended a beauty product and provided its reasons.
Please determine if the recommended beauty product is the most preferred one on the candidate list for you.

Some useful tips:
1. You need to first give the reasons, and then decide whether or not the recommended beauty product is the most preferred one on the candidate list for you.
2. Only use "yes" to indicate that it is the best recommendation, and use "no" to indicate that it is not.
3. Summarize your own interests based on your historical purchase records to make a judgment.

You must follow this output format: 
Reason: <your reason example>
Decision: <yes or no>

'''

user_memory_user_prompt='''The list of candidate beauty products is: {}.
You can focus on considering these beauty products: {}.
Here are the beauty products previously recommended by the recommendation system and the reasons for these recommendations, along with your reasons for thinking that the recommended beauty products were not the best choices:
{}

Now, the new beauty product recommended by the recommendation system is: {}.
The recommendation system provides the following reason: {}
Based on the above information, please determine if the newly recommended beauty product is the most preferred one on the candidate list for you.

'''

# build memory
rec_build_memory='''In round {}, the beauty product you recommended is {}.
The reason you gave for the recommendation is: {}
The reason the user provided for not considering this to be the best recommendation is: {}
'''
user_build_memory='''In round {}, the recommended beauty product is {}.
The reason given by the recommendation system is: {}
The reason you provided for not considering this the best recommendation is {}
'''
user_build_memory_2='''In round {}, the recommended beauty product is {}.
The reason given by the recommendation system is: {}
'''