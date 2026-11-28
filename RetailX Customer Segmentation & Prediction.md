# retailx-customer-segmentation
Customer segmentation for a retail chain using K-Means and a decision tree to classify new customer into the customer segments.

I built this model for the final assessment in one of my modules in my degree course in July 2025. It uses data from RetailX, a fictional national retail chain, to find groups of similar customers and then guess which group a new customer belongs to.

## Introduction
RetailX is a growing national retail chain with an ever-growing customer profile. Although they have gathered large amounts of demographic and behavioural data, they have been unable to clarify the types of customers. Through this project, data driven approach will be applied to uncover natural customer segments, profile their behaviours, and predict future customer groups.
The customer segmentation strategy uses unsupervised learning (K-Means Clustering) and supervised classification (Decision Tree). From the outcome, I will provide marketing suggestions for each segment based on their characteristics and the way they interact.

## Segment Discovery
I used K-Means clustering with Python scikit-learn to find natural customer segments in RetailX's customers. Other tools I used were pandas, matplotlib, and Jupyter Notebook.
First, I omitted the columns ‘customer no.’ and ‘segments’ from the dataset as they are not relevant for clustering and would skew the placement of the data points.
Before clustering, I applied StandardScaler to normalise the data. Next, I used the Elbow Method which consists of plotting the inertia values for K = 1 to 10. The “elbow point” indicated K = 5 was the optimal K. This meant I will get five clusters of customer segments. 

<img width="317" height="311" alt="image" src="https://github.com/user-attachments/assets/eada2cd7-7445-409d-a5cc-f55b4937f7cd" />
<img width="487" height="360" alt="image" src="https://github.com/user-attachments/assets/3864b218-86ca-4dba-939d-c2ae1e919fde" />


## Segment Profiling
### Descriptive Statistics and Relevant Boxplots
After the clusters were obtained, I used computed descriptive statistics of each cluster using Python. I was able to see their behaviour as well as demographic differences among the groups. Cluster 1 has 345 data points, cluster 2 has 256 data points, cluster 3 has 391 data points, cluster 4 has 482 data points and cluster 5 is the largest cluster with 526 data points. 
I chose to use boxplots to visualise the descriptive statistics so that outliers do not skew the visualisation of the data. Boxplots help detect outliers and the variability of data point within a cluster. The boxplots are visible in the file retailx_python_script.ipynb

<img width="321" height="725" alt="image" src="https://github.com/user-attachments/assets/c956fdb2-b9f3-4432-ac10-cb8478d3d498" />

The variable 'avg_order_size' shows that even though the box plot for cluster 4 has outliers, the box (which represents the interquartile range) is bigger and placed higher than the boxes of the other clusters. On the other hand, we can derive that cluster 1 has the lowest average order size because its boxplot is not as large and is placed the lowest compared to other clusters.

<img width="379" height="648" alt="image" src="https://github.com/user-attachments/assets/a2f37b0e-0492-4825-991c-21ea0fc8e041" />

The variable 'avg_order_freq' shows that even though the box plot for cluster 2 has multiple outliers, the box (which represents the interquartile range) is bigger and placed higher than the boxes of the other clusters. The smaller and lower boxplot indicates that the average order frequency is the lowest for cluster 4. 

<img width="304" height="284" alt="image" src="https://github.com/user-attachments/assets/4083f214-38ce-4477-bf3d-723566e53647" />

The crossbuy of clusters 2 and 3 are higher than the other clusters. If we compare clusters 2 and 3, 2 has a higher crossbuy than 3. For cluster 2, the variables 'avg_order_freq' and 'crossbuy' are likely to be correlated to each other due to the influence of another variable. The crossbuy for clusters 1, 4 and 5 are similar.

<img width="320" height="291" alt="image" src="https://github.com/user-attachments/assets/5c2aad3c-90ab-4612-a115-69448664ea6b" />

The box for cluster 2 is significantly higher than the other clusters for the variable 'multichannel'. we have seen this pattern for the previous variables 'avg_order_freq' and 'crossbuy'. However, it is unlikely that the variable 'multichannel' is influencing the former two variable. We believe a fourth variable is influencing these three variables.

<img width="401" height="593" alt="image" src="https://github.com/user-attachments/assets/94ed0d12-f5d8-404d-b608-765b1b8b8c4e" />

For the variable 'per_sale', we can see that cluster 3 generates the highest revenue for every purchase followed by cluster 2. The other clusters do not seem to be as significant in term of revenue generation per purchase.

<img width="320" height="305" alt="image" src="https://github.com/user-attachments/assets/58199dd2-90eb-446d-8887-c4f3840d9dd2" />

The tenure is on the highest end for cluster 3 compared to other clusters. Cluster 2 as well has a higher tenure compared to clusters 1, 4 and 5 but its box-plot skews more towards lower tenure.

<img width="314" height="288" alt="image" src="https://github.com/user-attachments/assets/a3bd1b73-700e-49c1-960c-318b815ea49a" />

Customers from cluster 3 are more likely to be married compared to customers from other clusters.

<img width="329" height="302" alt="image" src="https://github.com/user-attachments/assets/8721b3e8-c289-4014-bf17-e8b6e78f3863" />

Customers from clusters 1 and 5 are more likely to own a home compared to customers from other clusters. Customers from cluster 4 are least likely to own a home compared to customers from other clusters.

<img width="312" height="292" alt="image" src="https://github.com/user-attachments/assets/311b4ffc-0654-4979-ac0a-dc2f298b834f" />

The household size of cluster 1 is significantly higher than that of other clusters. Cluster 2 has the second highest household size, and they also have a high variability if household sizes within the cluster with no outliers. The household sizes for clusters 3 and 4 are comparatively lower and have lesser variability within them. Cluster 5 has the lowest variability of household size.

<img width="403" height="368" alt="image" src="https://github.com/user-attachments/assets/cad743e4-9d62-4c1d-8cc7-87528da1e558" />

Cluster 3 has a noticeably higher income compared to other clusters. The difference between the income of other clusters is not extremely significant.

<img width="295" height="727" alt="image" src="https://github.com/user-attachments/assets/71c5d419-e2d4-4345-90a8-9a8839bd92d4" />

The ‘avg_mktg_cnt’ is the highest for cluster 2 compared to other clusters. The variables ‘avg_order_freq,’ ‘crossbuy’, ‘multichannel’ and ‘tenure’ for cluster 2 are influenced by the high engagement with marketing. Cluster 3 has the lowest ‘avg_mktg_cnt’.

### Customer Segment Differentiation
#### Cluster 1 – Large Family Households
The order size and frequency of cluster 1 are on the lower end. However, out of all the variables, household size stands out the most for cluster 1. Hence, the variable household size (household_size) will be the defining variable of whether a customer belongs to cluster 1.

#### Cluster 2 – Engaged Frequent Buyers
Unlike cluster 1, cluster 2 has multiple variables that stand out compared to other clusters. Customers from this cluster tend to purchase very frequently and often opt for crossbuy and multichannel purchases. This cluster also has the second-highest household size, tenure, and  revenue per sale compared to other clusters. However, it is unlikely that the household size directly influences the high frequency of purchases. Rather, it is the high engagement with marketing that contributes to the high purchase frequency, which results in high sales. The defining variable for this cluster will be the average order frequency (avg_order_freq).

#### Cluster 3 – Loyal High-Expenditure Customers
Cluster 3 generates the highest revenue for every purchase and has their tenure on the higher end compared to other clusters. Additionally, customers from cluster 3 are more likely to be married and have a noticeably higher income compared to other clusters. However, they have a smaller household size and the lowest engagement with marketing. From this information, we can derive that customers from this cluster are already loyal towards RetailX 

#### Cluster 4 – High-Volume Buyers
Despite having some unusually huge orders from time to time, the typical order size for cluster 4 is still greater than other clusters. Customers from cluster 4 are also least likely to own a home compared to customers from other clusters but this variable is not the reason their order size is high. So, the defining variable for cluster  4 is the average order size (avg_order_size).

#### Cluster 5 – Average Consumer 
Customers from cluster 5 are more likely to own a home and have a household size skew to the lower end compared to customers from other clusters Otherwise, there is no variable where cluster 5 stands out. They are an average consumer who owns a home. Hence, their defining variable will be home ownership (own_home).

## Segment Prediction
A decision tree visualisation reveals the most vital decision rules. Using scikit-learn Decision Tree Classifier, I predicted the segment membership of new customers. The model was trained using key features such as household size, order frequency, tenure, order size, and home ownership.
The data was split into 60/40 for training and testing respectively, and a decision tree with max depth 4 was run. The model performed as follows on the test set:

<table>
  <thead>
    <tr><th>Metric</th><th>Score</th></tr>
  </thead>
  <tbody>
    <tr><td>Accuracy</td><td>84%</td></tr>
    <tr><td>Precision (macro)</td><td>82%</td></tr>
    <tr><td>Recall (macro)</td><td>82%</td></tr>
    <tr><td>F1-score (macro)</td><td>82%</td></tr>
  </tbody>
</table>

Hence, the decision tree can predict customer segments with an accuracy of 84%. 
For the full and clear image, please view the decision tree via the file retailx_python_script.ipynb.

<img width="470" height="236" alt="image" src="https://github.com/user-attachments/assets/6bb1ee41-7a90-45c0-943f-947cbc84e94c" />

Furthermore, a straightforward input interface was designed to classify new clients based on their values for household size, order frequency, tenure, order size, and home ownership. Example:

<img width="460" height="171" alt="image" src="https://github.com/user-attachments/assets/866f416d-2251-4c70-ac44-ff29bfa7695c" />

## Strategic Marketing Recommendations
I did segmentative and classification analysis which helps us to design marketing strategy for the following three segments. 

<table>
  <thead>
    <tr><th>Customer Segment</th><th>Promotion Type</th><th>Communication Channels</th><th>Frequency of Engagement</th><th>Justification</th></tr>
  </thead>
  <tbody>
    <tr><td>Large Family Households</td><td>Family packages, coupons and discounts on bulk purchases</td><td>Email with personalised offers, television commercials</td><td>Low-frequency (weekly or monthly) high-impact campaigns</td><td>Bigger families often need to buy in bulk to cover everyone's needs each week and month. Bulk purchases can be expensive, so discounts and coupons attract customers from this segment.</td></tr>
    <tr><td>Engaged Frequent Buyers</td><td>Bundled promotions and reward programs for repeat purchases, and a smoother purchasing process</td><td>Mobile app notifications, SMS</td><td>Weekly engagement campaigns</td><td>This segment already engages a lot with marketing. The campaigns should show that RetailX is not just a company that takes your money, but one that notices every transaction and values the support.</td></tr>
    <tr><td>Loyal High-Expenditure Customers</td><td>VIP and anniversary offers</td><td>Direct mail, personalised email</td><td>Monthly, relationship-focused messaging</td><td>Marketing that focuses on the relationship tells these customers they are recognised and valued for their loyalty and their high spending.</td></tr>
    <tr><td>High-Volume Buyers</td><td>Volume discounts, and free delivery once an order passes a set size</td><td>Email, mobile app notifications</td><td>Monthly, timed close to when they usually reorder</td><td>These customers already place big orders, so rewarding big baskets encourages more of the same. They also order less often than other groups, so a reminder around their usual reorder time can bring them back sooner.</td></tr>
    <tr><td>Average Consumer</td><td>Seasonal sales and a simple points card with small rewards, with some offers on home products</td><td>Email, social media</td><td>Low-frequency, a few times a year</td><td>Nothing stands out about this group, so a low-cost offer that reaches many people makes sense. The aim is to nudge them toward ordering more often or buying more per order. Since most of them own a home, home products are a good fit.</td></tr>
  </tbody>
</table>

## Conclusion
I built a customer segmentation pipeline for RetailX, using unsupervised and supervised learning as part of this project.
By using K-Means clustering, I found five customer groups that behave and engage differently as per their demographics. Each cluster was then described to emphasise the important characteristics, such as purchase frequency, tenure and responsiveness to marketing using descriptive statistics,
To add more value to this analysis, I also built a Decision Tree classifier which is capable of predicting the segment of new customers based on their behaviour. With an accuracy of 84%, the model proved effective and could be used in future for real-time personalisation.
I finally gave smart marketing recommendations for all five segments which included the best types of promotions and their communication and frequency. Data-driven marketing can help RetailX to personalise its outreach, build loyalty and drive long-term growth.

## Files
The whole code, along with the data visualisation and analysis, is in one notebook, retailx_python_script.ipynb.

## Limits and next steps
The elbow curve has consistent drops, not many steep drops, so I identified K=5. Adding silhouette scores would have increased certainty.
The decision tree predicts labels that I derived from K-Means made from the same dataset 'Modified RetailX.csv', and the 84% reflects that, not the segment numbers from the original dataset. The tree would differ on real business data.

The boxplots show that the groups differ, but they cannot tell us the entire story behind the numbers. I cannot say "high-engagement with marketing increases customer purchases" is certainly causation just because the variables have a positive correlation. To deduce causation, experimentation should be conducted.

## Tools
I used Python, pandas, scikit-learn, matplotlib, seaborn and Jupyter Notebook.
