#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import pymysql as connection
from datetime import datetime



# In[3]:


df['Tanggal'] = pd.to_datetime(df['Tanggal'])
today = (datetime.today())


# In[4]:


rfm= df.groupby('Id_Buyer').agg({'Tanggal': lambda date: (today - date.max()).days,
                                        'Id_Transaksi': lambda num: num.nunique(),
                                        'Total_Harga': lambda price: price.sum()})


# In[5]:


rfm['Tanggal'].plot(kind='hist', title = 'Recency Histogram')


# In[6]:


rfm['Id_Transaksi'].plot(kind='hist', title = 'Frequency Histogram')


# In[7]:


rfm['Total_Harga'].plot(kind='hist', title = 'Monetary Histogram')


# # RFM 3

# In[8]:


rfm["FrequencyScore"] = pd.cut(rfm["Id_Transaksi"], bins=[-1, 
                                                          np.percentile(rfm["Id_Transaksi"], 50), 
                                                          np.percentile(rfm["Id_Transaksi"], 75), 
                                                         rfm["Id_Transaksi"].max()], 
                                                         labels=[1, 2, 3]).astype("int")

rfm["RecencyScore"] = pd.cut(rfm["Tanggal"], bins=[-1, 
                                                          np.percentile(rfm["Tanggal"], 50), 
                                                          np.percentile(rfm["Tanggal"], 75), 
                                                         rfm["Tanggal"].max()], 
                                                         labels=[3, 2, 1]).astype("int")

rfm["MonetaryScore"] = pd.cut(rfm["Total_Harga"], bins=[-1, 
                                                          np.percentile(rfm["Total_Harga"], 50), 
                                                          np.percentile(rfm["Total_Harga"], 75), 
                                                         rfm["Total_Harga"].max()], 
                                                         labels=[1, 2, 3]).astype("int")


# In[9]:


rfm['total_score'] = rfm['FrequencyScore'] + rfm['RecencyScore'] + rfm['MonetaryScore']


# In[10]:


rfm['FrequencyScore'].value_counts(normalize=True).plot(kind='bar', title = 'FrequencyScore Histogram')


# In[11]:


rfm['RecencyScore'].value_counts(normalize=True).plot(kind='bar', title = 'RecencyScore Histogram')


# In[12]:


rfm['MonetaryScore'].value_counts(normalize=True).plot(kind='bar', title = 'MonetaryScore Histogram')


# In[13]:


(rfm['total_score'].value_counts(normalize=True)*100).plot(kind='bar', title = 'OverAllScore Histogram')


# In[14]:


rfm.groupby(['RecencyScore']).agg({'Tanggal':['min', 'max']})


# In[15]:


rfm.groupby(['FrequencyScore']).agg({'Id_Transaksi':['min', 'max']})


# In[16]:


rfm.groupby(['MonetaryScore']).agg({'Total_Harga':['min', 'max']})


# In[17]:


rfm.groupby(['total_score']).agg({'Tanggal':'mean','Id_Transaksi':'mean','Total_Harga':'mean'})


# In[18]:


rfm.loc[rfm['total_score']==9, 'description'] = 'Best Customers'
rfm.loc[(rfm['FrequencyScore']==3) & (rfm['MonetaryScore']==2) & (rfm['RecencyScore']<=2), 'description'] = 'Potential Customers'
rfm.loc[(rfm['FrequencyScore']==3) & (rfm['RecencyScore']==3) & (rfm['total_score']!=9), 'description'] = 'Loyal Customers'
rfm.loc[(rfm['MonetaryScore']==3) & (rfm['total_score']!=9) & (rfm['FrequencyScore']!=1), 'description'] = 'Big Spender Customers'
rfm.loc[(rfm['total_score']==3) & (rfm['FrequencyScore']==1) & (rfm['MonetaryScore']==1) & (rfm['RecencyScore']==1), 'description'] = 'Lost Cheap Customers'
rfm.loc[(rfm['RecencyScore']>=2) & (rfm['FrequencyScore']<=2), 'description'] = 'New Customers'
rfm.loc[(rfm['RecencyScore']<=2) & (rfm['FrequencyScore']<=2) & (rfm['total_score']>3) , 'description'] = 'Dormant Customers'


# In[19]:


rfm.groupby(['description']).agg({'Tanggal':'mean', 'Id_Transaksi':'mean', 'Total_Harga':'mean'})


# In[20]:


(rfm['description'].value_counts(normalize=True)*100).plot(kind='bar', title = 'Segmentation Description')


# In[21]:


rfm.isnull().sum()


# In[22]:


rfm


# https://towardsdatascience.com/implementing-customer-segmentation-using-rfm-analysis-with-pyspark-3aed363f1d53

# # RFM 4

# In[23]:


rfm_4= df.groupby('Id_Buyer').agg({'Tanggal': lambda date: (today - date.max()).days,
                                        'Id_Transaksi': lambda num: num.nunique(),
                                        'Total_Harga': lambda price: price.sum()})


# In[24]:


rfm_4["FrequencyScore"] = pd.cut(rfm_4["Id_Transaksi"], bins=[-1,
                                                          np.percentile(rfm["Id_Transaksi"], 25),
                                                          np.percentile(rfm["Id_Transaksi"], 50), 
                                                          np.percentile(rfm["Id_Transaksi"], 75), 
                                                         rfm_4["Id_Transaksi"].max()], 
                                                         labels=[1, 2, 3, 4]).astype("int")

rfm_4["RecencyScore"] = pd.cut(rfm_4["Tanggal"], bins=[-1, 
                                                          np.percentile(rfm["Tanggal"], 25),
                                                          np.percentile(rfm["Tanggal"], 50), 
                                                          np.percentile(rfm["Tanggal"], 75), 
                                                         rfm_4["Tanggal"].max()], 
                                                         labels=[4, 3, 2, 1]).astype("int")

rfm_4["MonetaryScore"] = pd.cut(rfm_4["Total_Harga"], bins=[-1,
                                                          np.percentile(rfm["Total_Harga"], 25),
                                                          np.percentile(rfm["Total_Harga"], 50), 
                                                          np.percentile(rfm["Total_Harga"], 75), 
                                                         rfm_4["Total_Harga"].max()], 
                                                         labels=[1, 2, 3, 4]).astype("int")


# In[25]:


rfm_4['total_score'] = rfm_4['FrequencyScore'] + rfm_4['RecencyScore'] + rfm_4['MonetaryScore']


# In[26]:


rfm_4['FrequencyScore'].value_counts(normalize=True).plot(kind='bar', title = 'FrequencyScore Histogram')


# In[27]:


rfm_4['RecencyScore'].value_counts(normalize=True).plot(kind='bar', title = 'RecencyScore Histogram')


# In[28]:


rfm_4['MonetaryScore'].value_counts(normalize=True).plot(kind='bar', title = 'MonetaryScore Histogram')


# In[29]:


(rfm_4['total_score'].value_counts(normalize=True)*100).plot(kind='bar', title = 'OverAllScore Histogram')


# In[30]:


rfm_4.groupby(['RecencyScore']).agg({'Tanggal':['min', 'max']})


# In[31]:


rfm_4.groupby(['FrequencyScore']).agg({'Id_Transaksi':['min', 'max']})


# In[32]:


rfm_4.groupby(['MonetaryScore']).agg({'Total_Harga':['min', 'max']})


# In[33]:


rfm_4.groupby(['total_score']).agg({'Tanggal':'mean','Id_Transaksi':'mean','Total_Harga':'mean'})


# In[34]:


rfm_4.loc[rfm_4['total_score']>=9, 'description'] = 'Best Customers'
rfm_4.loc[(rfm_4['FrequencyScore']==4) & ((rfm_4['MonetaryScore']==2)|(rfm_4['MonetaryScore']==3)) & (rfm_4['RecencyScore']<=2), 'description'] = 'Potential Customers'
rfm_4.loc[(rfm_4['FrequencyScore']==4) & (rfm_4['RecencyScore']==4) & (rfm_4['total_score']!=12), 'description'] = 'Loyal Customers'
rfm_4.loc[(rfm_4['MonetaryScore']==4) & (rfm_4['total_score']!=12) & (rfm_4['FrequencyScore']!=1), 'description'] = 'Big Spender Customers'
rfm_4.loc[(rfm_4['total_score']==3) & (rfm_4['FrequencyScore']==1) & (rfm_4['MonetaryScore']==1) & (rfm_4['RecencyScore']==1), 'description'] = 'Lost Cheap Customers'
rfm_4.loc[(rfm_4['RecencyScore']>=2) & (rfm_4['FrequencyScore']<=3), 'description'] = 'New Customers'
rfm_4.loc[(rfm_4['RecencyScore']<=3) & (rfm_4['FrequencyScore']<=3) & (rfm_4['total_score']>3) , 'description'] = 'Dormant Customers'


# In[35]:


rfm_4.groupby(['description']).agg({'Tanggal':'mean', 'Id_Transaksi':'mean', 'Total_Harga':'mean'})


# In[36]:


(rfm_4['description'].value_counts(normalize=True)*100).plot(kind='bar', title = 'Segmentation Description')


# In[37]:


rfm_4.isnull().sum()


# In[57]:


summary = (rfm_4.reset_index()).merge(rfm.reset_index(), how = 'inner', left_on='Id_Buyer', right_on='Id_Buyer', suffixes=('_4', '_3'))


# In[45]:


summary[summary['description_x']!=summary['description_y']].shape[0]/summary.shape[0]


# In[58]:


pd.crosstab(summary['description_4'], summary['description_3'])


# https://towardsdatascience.com/an-rfm-customer-segmentation-with-python-cf7be647733d
# https://www.barilliance.com/rfm-analysis/

# # RFM 5

# In[37]:


rfm= df.groupby('Id_Buyer').agg({'Tanggal': lambda date: (today - date.max()).days,
                                        'Id_Transaksi': lambda num: num.nunique(),
                                        'Total_Harga': lambda price: price.sum()})


# In[38]:


rfm["FrequencyScore"] = pd.cut(rfm["Id_Transaksi"], bins=[-1,
                                                          np.percentile(rfm["Id_Transaksi"], 20),
                                                          np.percentile(rfm["Id_Transaksi"], 40),
                                                          np.percentile(rfm["Id_Transaksi"], 60), 
                                                          np.percentile(rfm["Id_Transaksi"], 80), 
                                                         rfm["Id_Transaksi"].max()], 
                                                         labels=[1, 2, 3, 4, 5]).astype("int")

rfm["RecencyScore"] = pd.cut(rfm["Tanggal"], bins=[-1, 
                                                          np.percentile(rfm["Tanggal"], 20),
                                                          np.percentile(rfm["Tanggal"], 40),
                                                          np.percentile(rfm["Tanggal"], 60), 
                                                          np.percentile(rfm["Tanggal"], 80), 
                                                         rfm["Tanggal"].max()], 
                                                         labels=[5, 4, 3, 2, 1]).astype("int")

rfm["MonetaryScore"] = pd.cut(rfm["Total_Harga"], bins=[-1,
                                                          np.percentile(rfm["Total_Harga"], 20),
                                                          np.percentile(rfm["Total_Harga"], 40),
                                                          np.percentile(rfm["Total_Harga"], 60), 
                                                          np.percentile(rfm["Total_Harga"], 80), 
                                                         rfm["Total_Harga"].max()], 
                                                         labels=[1, 2, 3, 4, 5]).astype("int")


# In[39]:


rfm['total_score'] = rfm['FrequencyScore'] + rfm['RecencyScore'] + rfm['MonetaryScore']


# In[40]:


rfm['FrequencyScore'].value_counts(normalize=True).plot(kind='bar', title = 'FrequencyScore Histogram')


# In[41]:


rfm['RecencyScore'].value_counts(normalize=True).plot(kind='bar', title = 'RecencyScore Histogram')


# In[42]:


rfm['MonetaryScore'].value_counts(normalize=True).plot(kind='bar', title = 'MonetaryScore Histogram')


# In[43]:


(rfm['total_score'].value_counts(normalize=True)*100).plot(kind='bar', title = 'OverAllScore Histogram')


# In[44]:


rfm.groupby(['RecencyScore']).agg({'Tanggal':['min', 'max']})


# In[45]:


rfm.groupby(['FrequencyScore']).agg({'Id_Transaksi':['min', 'max']})


# In[46]:


rfm.groupby(['MonetaryScore']).agg({'Total_Harga':['min', 'max']})


# In[47]:


rfm.groupby(['total_score']).agg({'Tanggal':'mean','Id_Transaksi':'mean','Total_Harga':'mean'})


# In[64]:


rfm.loc[rfm['total_score']>=13, 'description'] = 'Best Customers'
rfm.loc[(rfm['FrequencyScore']==5) & ((rfm['MonetaryScore']==3)|(rfm['MonetaryScore']==4)) & (rfm['RecencyScore']<=3), 'description'] = 'Potential Customers'
rfm.loc[(rfm['FrequencyScore']==5) & (rfm['RecencyScore']==5) & (rfm['total_score']!=15), 'description'] = 'Loyal Customers'
rfm.loc[(rfm['MonetaryScore']==5) & (rfm['total_score']!=15) & (rfm['FrequencyScore']!=1), 'description'] = 'Big Spender Customers'
rfm.loc[(rfm['total_score']==3) & (rfm['FrequencyScore']==1) & (rfm['MonetaryScore']==1) & (rfm['RecencyScore']==1), 'description'] = 'Lost Cheap Customers'
rfm.loc[(rfm['RecencyScore']>=3) & (rfm['FrequencyScore']<=3), 'description'] = 'New Customers'
rfm.loc[(rfm['RecencyScore']<=3) & (rfm['FrequencyScore']<=3) & (rfm['total_score']>3) , 'description'] = 'Dormant Customers'


# In[76]:


rfm["RFM_Score"] = rfm["RecencyScore"].astype(str) +rfm["FrequencyScore"].astype(str) + rfm["MonetaryScore"].astype(str)


# In[75]:


seg_map = {
    r'[1-2][1-2]': 'Hibernating',
    r'[1-2][3-4]': 'At Risk',
    r'[1-2]5': 'Can\'t Loose',
    r'3[1-2]': 'About to Sleep',
    r'33': 'Need Attention',
    r'[3-4][4-5]': 'Loyal Customers',
    r'41': 'Promising',
    r'51': 'New Customers',
    r'[4-5][2-3]': 'Potential Loyalists',
    r'5[4-5]': 'Champions'
}


# In[77]:


rfm['description'] = rfm['RecencyScore'].astype(str) + rfm['FrequencyScore'].astype(str)
rfm['description'] = rfm['description'].replace(seg_map, regex=True)


# In[78]:


rfm.groupby(['description']).agg({'Tanggal':'mean', 'Id_Transaksi':'mean', 'Total_Harga':'mean'})


# In[79]:


(rfm['description'].value_counts(normalize=True)*100).plot(kind='bar', title = 'Segmentation Description')


# In[80]:


rfm.isnull().sum()


# https://medium.com/@ugursavci/customer-segmentation-using-rfm-analysis-in-python-218a3255f714
# https://www.researchgate.net/publication/228399859_A_review_of_the_application_of_RFM_model
