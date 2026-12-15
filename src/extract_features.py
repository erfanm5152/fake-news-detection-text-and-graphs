import os

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def draw_graph(graph, weight_on=False, title=''):
    if weight_on:
        graph_temp = graph.copy()
        max_weight = max([d['weight'] for u, v, d in graph.edges(data=True)])
        for edge in graph_temp.edges():
            graph_temp.edges()[edge]['weight'] = 1 / int(graph_temp.edges()[edge]['weight'].total_seconds() + 1)
        nx.set_node_attributes(graph, nx.spring_layout(graph_temp, seed=0), 'pos')
    else:
        nx.set_node_attributes(graph, nx.spring_layout(graph, seed=0, weight=None), 'pos')
    edge_x = []
    edge_y = []
    for edge in graph.edges():
        x0, y0 = graph.nodes[edge[0]]['pos']
        x1, y1 = graph.nodes[edge[1]]['pos']
        edge_x.append(x0)
        edge_x.append(x1)
        edge_x.append(None)
        edge_y.append(y0)
        edge_y.append(y1)
        edge_y.append(None)

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='text',
        mode='lines')

    node_x = []
    node_y = []
    for node in graph.nodes():
        x, y = graph.nodes[node]['pos']
        node_x.append(x)
        node_y.append(y)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        marker=dict(
            colorscale='YlGnBu',
            reversescale=True,
            color=[],
            size=10,
            line_width=2))

    colors_dict = {
        "توییت": "red",
        "ریتوییت": "blue",
        "پاسخ": "green",
        "کامنت": "yellow",
        "خبر": "black",
        "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده": "#FF6803",
        "(در سامانه ثبت نشده است) ریتوییتی که در داده ها نبوده": "#03d7fc",
        "(در سامانه ثبت نشده است) پاسخی که در داده ها نبوده": "#03fc0b"
    }

    node_trace.text = [str(node) for node in graph.nodes()]
    node_trace.marker.color = [colors_dict[graph.nodes()[node]['type']] for node in graph.nodes()]

    node_trace.name = 'Nodes'
    edge_trace.name = 'Edges'

    legend_traces = []
    for node_type, color in colors_dict.items():
        legend_trace = go.Scatter(
            x=[None],
            y=[None],
            mode='markers',
            marker=dict(
                size=10,
                color=color,
                line=dict(width=2)
            ),
            name=node_type
        )
        legend_traces.append(legend_trace)

    fig = go.Figure(data=[edge_trace, node_trace] + legend_traces,
                    layout=go.Layout(
                        titlefont_size=16,
                        showlegend=True,
                        hovermode='closest',
                        margin=dict(b=20, l=5, r=5, t=40),
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)),
                    )

    fig.update_layout(title=title, template='plotly')

    return fig


def prepare_df(df):
    df = df[df['نوع توییت'] != 'کامنت']
    df.reset_index(inplace=True)
    df['شناسه توییت'] = df['شناسه توییت'].apply(lambda identifier: identifier[1:-1])
    df['ریپلای به توییت'] = df['ریپلای به توییت'].apply(lambda id: 'nan' if str(id) == 'nan' else id)
    df['شناسه توییت اصلی'] = df['شناسه توییت اصلی'].apply(lambda id: 'None' if str(id) == 'nan' or id == None else id)
    df['تاریخ'] = pd.to_datetime(df['تاریخ'])
    df.loc[len(df)] = ['خبر', df['تاریخ'].min(), 'تاریخ شمسی', 'خبر', 0, 0, 'None', 'nan']
    return df


def create_retweet_graph(df):
    df_temp = df.set_index('شناسه توییت')
    G_without_unknown_tweets = nx.Graph()
    G_with_unknown_tweets = nx.Graph()
    for tweet_id in df_temp.index:
        if df_temp['نوع توییت'][tweet_id] not in {'پاسخ'}:
            G_without_unknown_tweets.add_node(tweet_id)
            G_with_unknown_tweets.add_node(tweet_id)

    for tweet_id, retweet_id, type_tweet in zip(df['شناسه توییت'], df['شناسه توییت اصلی'], df['نوع توییت']):
        if type_tweet not in {'پاسخ'}:
            if retweet_id != 'None' and retweet_id in set(df['شناسه توییت']) and df_temp['نوع توییت'][
                retweet_id] != 'پاسخ':  # TODO bashe ya nabashe???
                G_without_unknown_tweets.add_edge(retweet_id, tweet_id)
            if retweet_id != 'None':
                if retweet_id in set(df['شناسه توییت']):
                    if df_temp['نوع توییت'][retweet_id] != 'پاسخ':
                        G_with_unknown_tweets.add_edge(retweet_id, tweet_id)
                else:
                    G_with_unknown_tweets.add_edge(retweet_id, tweet_id)

    for node in G_without_unknown_tweets.nodes():
        if node not in set(df['شناسه توییت']) or df_temp["نوع توییت"][node] == "توییت":
            G_without_unknown_tweets.add_edge(node, "خبر")

    for node in G_with_unknown_tweets.nodes():
        if node not in set(df['شناسه توییت']) or df_temp["نوع توییت"][node] == "توییت":
            G_with_unknown_tweets.add_edge(node, "خبر")

    temp = list(G_without_unknown_tweets.nodes())
    for node in temp:
        if df_temp["نوع توییت"][node] == "توییت" and len(G_without_unknown_tweets[node]) != (
                df_temp["ریتوییت ها"][node] + 1):
            for i in range(df_temp["ریتوییت ها"][node] + 1 - len(G_without_unknown_tweets[node])):
                G_without_unknown_tweets.add_edge(node, "temp-" + node + f"-{i}")

    temp = list(G_with_unknown_tweets.nodes())
    for node in temp:
        if node in set(df['شناسه توییت']) and df_temp["نوع توییت"][node] == "توییت" and len(
                G_with_unknown_tweets[node]) != (df_temp["ریتوییت ها"][node] + 1):
            for i in range(df_temp["ریتوییت ها"][node] + 1 - len(G_with_unknown_tweets[node])):
                G_with_unknown_tweets.add_edge(node, "temp-" + node + f"-{i}")
    times = {}
    for tweet_id, time in zip(df['شناسه توییت'], df['تاریخ']):
        times[tweet_id] = time
    time_diff = {}
    for edge in G_without_unknown_tweets.edges():
        # if edge[0] == "خبر" or edge[1] == "خبر" or edge[0] not in set(data['شناسه توییت']) or edge[1] not in set(data['شناسه توییت']):
        #   continue
        if edge[0] in set(df['شناسه توییت']) and edge[1] in set(df['شناسه توییت']):
            time_diff[edge] = abs(times[edge[0]] - times[edge[1]])
    nx.set_edge_attributes(G_without_unknown_tweets, time_diff, 'weight')
    node_colors = {
        "توییت": "red",
        "ریتوییت": "blue",
        "پاسخ": "green",
        "کامنت": "yellow",
        "خبر": "black",
        "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده": "#FF6803",
        "(در سامانه ثبت نشده است) ریتوییتی که در داده ها نبوده": "#03d7fc"
    }

    colors = []
    types = {}
    for id in G_without_unknown_tweets.nodes():
        if id in set(df_temp.index):
            colors.append(node_colors[df_temp['نوع توییت'][id]])
            types[id] = df_temp['نوع توییت'][id]
        else:
            colors.append("#03d7fc")
            types[id] = "(در سامانه ثبت نشده است) ریتوییتی که در داده ها نبوده"
    nx.set_node_attributes(G_without_unknown_tweets, types, 'type')
    nx.set_node_attributes(G_without_unknown_tweets, times, 'time')

    colors = []
    types = {}
    for id in G_with_unknown_tweets.nodes():
        if id in set(df_temp.index):
            colors.append(node_colors[df_temp['نوع توییت'][id]])
            types[id] = df_temp['نوع توییت'][id]
        else:
            if str(id).startswith("temp"):
                colors.append("#03d7fc")
                types[id] = "(در سامانه ثبت نشده است) ریتوییتی که در داده ها نبوده"
            else:
                colors.append("#FF6803")
                types[id] = "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"
    nx.set_node_attributes(G_with_unknown_tweets, types, 'type')

    return G_without_unknown_tweets, G_with_unknown_tweets


def create_reply_graph(df):
    df_temp = df.set_index('شناسه توییت')
    G_without_unknown_tweets = nx.Graph()
    for tweet_id in df_temp.index:
        if df_temp['نوع توییت'][tweet_id] not in {'ریتوییت', 'پاسخ'}:
            G_without_unknown_tweets.add_node(tweet_id)
        if df_temp['نوع توییت'][tweet_id] in {'پاسخ'}:
            if df_temp['ریپلای به توییت'][tweet_id] in set(df['شناسه توییت']):
                G_without_unknown_tweets.add_node(tweet_id)

    for tweet_id, main_tweet_id, type_tweet in zip(df['شناسه توییت'], df['ریپلای به توییت'], df['نوع توییت']):
        if type_tweet not in {'ریتوییت'}:
            if main_tweet_id != 'nan' and main_tweet_id in set(df['شناسه توییت']):
                G_without_unknown_tweets.add_edge(main_tweet_id, tweet_id)

    for node in G_without_unknown_tweets.nodes():
        if node not in set(df['شناسه توییت']) or df_temp["نوع توییت"][node] == "توییت":
            G_without_unknown_tweets.add_edge(node, "خبر")

    temp = list(G_without_unknown_tweets.nodes())
    for node in temp:
        if len(G_without_unknown_tweets[node]) != (df_temp["تعداد پاسخ"][node] + 1) and node != "خبر":
            if not node.startswith('temp'):
                if df_temp['نوع توییت'][node] == 'توییت':
                    for i in range(df_temp["تعداد پاسخ"][node] + 1 - len(G_without_unknown_tweets[node])):
                        G_without_unknown_tweets.add_edge(node, "temp-" + node + f"-{i}")
    times = {}
    for tweet_id, time in zip(df['شناسه توییت'], df['تاریخ']):
        times[tweet_id] = time
    time_diff = {}
    for edge in G_without_unknown_tweets.edges():
        # if edge[0] == "خبر" or edge[1] == "خبر" or edge[0] not in set(df['شناسه توییت']) or edge[1] not in set(df['شناسه توییت']):
        #   continue
        if edge[0] in set(df['شناسه توییت']) and edge[1] in set(df['شناسه توییت']):
            time_diff[edge] = abs(times[edge[0]] - times[edge[1]])
    nx.set_edge_attributes(G_without_unknown_tweets, time_diff, 'weight')
    node_colors = {
        "توییت": "red",
        "ریتوییت": "blue",
        "پاسخ": "green",
        "کامنت": "yellow",
        "خبر": "black",
        "(در سامانه ثبت نشده است) پاسخی که در داده ها نبوده": "#03fc0b"
    }
    colors = []
    types = {}
    for id in G_without_unknown_tweets.nodes():
        if id in set(df_temp.index):
            colors.append(node_colors[df_temp['نوع توییت'][id]])
            types[id] = df_temp['نوع توییت'][id]
        else:
            colors.append("#03fc0b")
            types[id] = "(در سامانه ثبت نشده است) پاسخی که در داده ها نبوده"
    nx.set_node_attributes(G_without_unknown_tweets, types, 'type')
    nx.set_node_attributes(G_without_unknown_tweets, times, 'time')

    return G_without_unknown_tweets


def extract_s1(graph):
    shortest_paths = nx.shortest_path_length(graph, source="خبر")
    s1_feature = max(shortest_paths.values())
    return s1_feature


def extract_s2(graph):
    s2_feature = nx.number_of_nodes(graph)
    return s2_feature


def extract_s3(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    s3_feature = max(degrees.values()) - 1
    return s3_feature


def extract_s4(graph):
    s4_feature = nx.degree(graph, 'خبر')
    return s4_feature


def extract_s5(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    max_out_degree_node = max(degrees, key=degrees.get)
    s5_feature = nx.shortest_path_length(graph, source=max_out_degree_node, target='خبر')
    return s5_feature


def extract_s6(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    node_with_children = [node for node, degree in degrees.items() if degree >= 2]
    s6_feature = len(node_with_children)
    return s6_feature


def extract_s7(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    node_with_children = [node for node, degree in degrees.items() if degree >= 2]
    number = len(node_with_children)
    number_of_tweets = len([node for node in graph.nodes() if graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
        'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"])
    s7_feature = number / number_of_tweets
    return s7_feature


def extract_s10(graph):
    shortest_paths = nx.shortest_path_length(graph, source="خبر")
    s10_feature = max(shortest_paths.values())
    return s10_feature


def extract_s11(graph):
    s11_feature = nx.number_of_nodes(graph)
    return s11_feature


def extract_s12(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    s12_feature = max(degrees.values()) - 1
    return s12_feature


def extract_s13(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    node_with_children = [node for node, degree in degrees.items() if
                          (degree >= 2 and graph.nodes[node]['type'] == 'توییت')]
    s13_feature = len(node_with_children)
    return s13_feature


def extract_s14(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    node_with_children = [node for node, degree in degrees.items() if
                          (degree >= 2 and graph.nodes[node]['type'] == 'توییت')]
    number = len(node_with_children)
    number_of_tweets = len([node for node in graph.nodes() if graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
        'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"])
    s14_feature = number / number_of_tweets
    return s14_feature


def extract_t1(graph):
    tweet_nodes = [node for node in graph.nodes() if graph.nodes[node]['type'] == 'توییت']
    delta_times = []
    for node in tweet_nodes:
        retweet_delta_times = []
        for retweet in graph[node]:
            if retweet != 'خبر' and not str(retweet).startswith("temp"):
                retweet_delta_times.append(graph[node][retweet]['weight'].total_seconds())
        if len(retweet_delta_times) != 0:
            delta_times = delta_times + retweet_delta_times
    t1_feature = pd.to_timedelta(0)
    if len(delta_times) != 0:
        t1_feature = np.mean(delta_times)
    return pd.to_timedelta(t1_feature, unit='s')


# counter = 0
def extract_t2(graph):
    # global counter
    # print(counter)
    # counter+=1
    first_tweet_time = min([graph.nodes[node]['time'] for node in graph.nodes() if
                            graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                                'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"])
    retweets = [graph.nodes[node]['time'] for node in graph.nodes() if graph.nodes[node]['type'] == 'ریتوییت']
    t2_feature = pd.to_timedelta(0)
    if len(retweets) > 0:
        last_retweet_time = max(retweets)
        t2_feature = last_retweet_time - first_tweet_time

    return t2_feature


def extract_t3(graph):
    first_tweet_time = min([graph.nodes[node]['time'] for node in graph.nodes() if
                            graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                                'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"])
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    max_out_degree_node = max(degrees, key=degrees.get)
    t3_feature = graph.nodes[max_out_degree_node]['time'] - first_tweet_time
    return t3_feature


def extract_t4(graph):
    first_tweet_time = min([graph.nodes[node]['time'] for node in graph.nodes() if
                            graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                                'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"])
    last_tweet_time = max([graph.nodes[node]['time'] for node in graph.nodes() if
                           graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                               'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"])
    t4_feature = last_tweet_time - first_tweet_time
    return t4_feature


def extract_t5(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    max_out_degree_node = max(degrees,
                              key=degrees.get)  # (به عبارتی درجه خروجی به دست آید) برای کم کردن یال مربوط به وصل شدن به گره خبر
    retweet_delta_times = []
    for retweet in graph[max_out_degree_node]:
        if retweet != 'خبر' and not str(retweet).startswith("temp"):
            retweet_delta_times.append(graph[max_out_degree_node][retweet]['weight'])
    t5_feature = pd.to_timedelta(0)
    if len(retweet_delta_times) != 0:
        t5_feature = max(retweet_delta_times)
    return t5_feature


def extract_t6(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    max_out_degree_node = max(degrees,
                              key=degrees.get)  # (به عبارتی درجه خروجی به دست آید) برای کم کردن یال مربوط به وصل شدن به گره خبر
    retweet_delta_times = []
    for retweet in graph[max_out_degree_node]:
        if retweet != 'خبر' and not str(retweet).startswith("temp"):
            retweet_delta_times.append(graph[max_out_degree_node][retweet]['weight'].total_seconds())
    t6_feature = pd.to_timedelta(0)
    if len(retweet_delta_times) != 0:
        t6_feature = np.mean(retweet_delta_times)
    return pd.to_timedelta(t6_feature, unit='s')


def extract_t7(graph):
    t7_feature = np.mean(
        [(graph.nodes[node]['time'] - graph.nodes['خبر']['time']).total_seconds() for node in graph.nodes() if
         graph.nodes[node]['type'] == 'توییت'])
    return pd.to_timedelta(t7_feature, unit='s')


def extract_t8(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    node_with_children = [node for node, degree in degrees.items() if
                          degree >= 2 and graph.nodes[node]['type'] == 'توییت']
    delta_times = []
    for node in node_with_children:
        temp = []
        for retweet in graph[node]:
            if retweet != 'خبر' and not str(retweet).startswith("temp"):
                temp.append(graph[node][retweet]['weight'])
        if len(temp) != 0:
            delta_times.append(min(temp))
    t8_feature = pd.to_timedelta(0)
    if len(delta_times) != 0:
        t8_feature = np.mean(delta_times)
    return t8_feature


def extract_t9(graph):
    tweet_nodes = [node for node in graph.nodes() if graph.nodes[node]['type'] == 'توییت']
    delta_times = []
    for node in tweet_nodes:
        reply_delta_times = []
        for reply in graph[node]:
            if reply != 'خبر' and not str(reply).startswith("temp"):
                reply_delta_times.append(graph[node][reply]['weight'])
        if len(reply_delta_times) != 0:
            delta_times = delta_times + reply_delta_times
    t9_feature = pd.to_timedelta(0)
    if len(delta_times) != 0:
        t9_feature = np.mean(delta_times)
    return t9_feature


def extract_t10(graph):
    timestamp_dict = {node: graph.nodes[node]['time'] for node in graph.nodes() if
                      graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                          'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"}
    first_tweet = min(timestamp_dict, key=timestamp_dict.get)
    reply_delta_times = []
    for reply in graph[first_tweet]:
        if reply != 'خبر' and not str(reply).startswith("temp"):
            reply_delta_times.append(graph[first_tweet][reply]['weight'])
    t10_feature = pd.to_timedelta(0)
    if len(reply_delta_times) != 0:
        t10_feature = min(reply_delta_times)
    return t10_feature


def extract_t11(graph):
    timestamp_dict = {node: graph.nodes[node]['time'] for node in graph.nodes() if
                      graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                          'type'] == "(در سامانه ثبت نشده است) توییتی که در داده ها نبوده"}
    first_tweet = min(timestamp_dict, key=timestamp_dict.get)
    reply_delta_times = []
    for reply in graph[first_tweet]:
        if reply != 'خبر' and not str(reply).startswith("temp"):
            reply_delta_times.append(graph[first_tweet][reply]['weight'])
    t11_feature = pd.to_timedelta(0)
    if len(reply_delta_times) != 0:
        t11_feature = max(reply_delta_times)
    return t11_feature


def extract_t12(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    max_out_degree_node = max(degrees, key=degrees.get)
    reply_delta_times = []
    for reply in graph[max_out_degree_node]:
        if reply != 'خبر' and not str(reply).startswith("temp"):
            reply_delta_times.append(graph[max_out_degree_node][reply]['weight'])
    t12_feature = pd.to_timedelta(0)
    if len(reply_delta_times) != 0:
        t12_feature = np.mean(reply_delta_times)
    return t12_feature


print("read news data and create graphs for news")
parent_folder = ".\\news"
graphs_list = []
for i in range(1, 19):
    df = pd.read_csv(f"{parent_folder}\\{i}\\news{i}.csv", index_col=0,
                     dtype={'ریپلای به توییت': str, 'شناسه توییت اصلی': str}) # this file contains all tweets, retweets and replies related to the news
    df = prepare_df(df)
    reply_graph = create_reply_graph(df)
    retweet_graphs = create_retweet_graph(df)
    graphs_list.append({'reply_graph': reply_graph, 'retweet_graph': retweet_graphs[0],
                        'retweet_graph_with_unknown': retweet_graphs[1]})
    print(f"\t{i}")

print('extract features')
df = pd.DataFrame(graphs_list)
df['S1'] = df['retweet_graph'].apply(extract_s1)
df['S2'] = df['retweet_graph'].apply(extract_s2)
df['S3'] = df['retweet_graph'].apply(extract_s3)
df['S4'] = df['retweet_graph'].apply(extract_s4)
df['S5'] = df['retweet_graph'].apply(extract_s5)
df['S6'] = df['retweet_graph'].apply(extract_s6)
df['S7'] = df['retweet_graph'].apply(extract_s7)
df['S10'] = df['reply_graph'].apply(extract_s10)
df['S11'] = df['reply_graph'].apply(extract_s11)
df['S12'] = df['reply_graph'].apply(extract_s12)
df['S13'] = df['reply_graph'].apply(extract_s13)
df['S14'] = df['reply_graph'].apply(extract_s14)
df['T1'] = df['retweet_graph'].apply(extract_t1)
df['T2'] = df['retweet_graph'].apply(extract_t2)
df['T3'] = df['retweet_graph'].apply(extract_t3)
df['T4'] = df['retweet_graph'].apply(extract_t4)
df['T5'] = df['retweet_graph'].apply(extract_t5)
df['T6'] = df['retweet_graph'].apply(extract_t6)
df['T7'] = df['retweet_graph'].apply(extract_t7)
df['T8'] = df['retweet_graph'].apply(extract_t8)
df['T9'] = df['reply_graph'].apply(extract_t9)
df['T10'] = df['reply_graph'].apply(extract_t10)
df['T11'] = df['reply_graph'].apply(extract_t11)
df['T12'] = df['reply_graph'].apply(extract_t12)

df['T1'] = df['T1'].dt.total_seconds()
df['T2'] = df['T2'].dt.total_seconds()
df['T3'] = df['T3'].dt.total_seconds()
df['T4'] = df['T4'].dt.total_seconds()
df['T5'] = df['T5'].dt.total_seconds()
df['T6'] = df['T6'].dt.total_seconds()
df['T7'] = df['T7'].dt.total_seconds()
df['T8'] = df['T8'].dt.total_seconds()
df['T9'] = df['T9'].dt.total_seconds()
df['T10'] = df['T10'].dt.total_seconds()
df['T11'] = df['T11'].dt.total_seconds()
df['T12'] = df['T12'].dt.total_seconds()

df.drop(['retweet_graph', 'reply_graph', 'retweet_graph_with_unknown'], axis=1).to_csv(
    f"sample_graph_features.csv", index=False)

df = pd.DataFrame(graphs_list)
df['S1'] = df['retweet_graph_with_unknown'].apply(extract_s1)
df['S2'] = df['retweet_graph_with_unknown'].apply(extract_s2)
df['S3'] = df['retweet_graph_with_unknown'].apply(extract_s3)
df['S4'] = df['retweet_graph_with_unknown'].apply(extract_s4)
df['S5'] = df['retweet_graph_with_unknown'].apply(extract_s5)
df['S6'] = df['retweet_graph_with_unknown'].apply(extract_s6)
df['S7'] = df['retweet_graph_with_unknown'].apply(extract_s7)
df['S10'] = df['reply_graph'].apply(extract_s10)
df['S11'] = df['reply_graph'].apply(extract_s11)
df['S12'] = df['reply_graph'].apply(extract_s12)
df['S13'] = df['reply_graph'].apply(extract_s13)
df['S14'] = df['reply_graph'].apply(extract_s14)
df['T1'] = df['retweet_graph'].apply(extract_t1)
df['T2'] = df['retweet_graph'].apply(extract_t2)
df['T3'] = df['retweet_graph'].apply(extract_t3)
df['T4'] = df['retweet_graph'].apply(extract_t4)
df['T5'] = df['retweet_graph'].apply(extract_t5)
df['T6'] = df['retweet_graph'].apply(extract_t6)
df['T7'] = df['retweet_graph'].apply(extract_t7)
df['T8'] = df['retweet_graph'].apply(extract_t8)
df['T9'] = df['reply_graph'].apply(extract_t9)
df['T10'] = df['reply_graph'].apply(extract_t10)
df['T11'] = df['reply_graph'].apply(extract_t11)
df['T12'] = df['reply_graph'].apply(extract_t12)

df['T1'] = df['T1'].dt.total_seconds()
df['T2'] = df['T2'].dt.total_seconds()
df['T3'] = df['T3'].dt.total_seconds()
df['T4'] = df['T4'].dt.total_seconds()
df['T5'] = df['T5'].dt.total_seconds()
df['T6'] = df['T6'].dt.total_seconds()
df['T7'] = df['T7'].dt.total_seconds()
df['T8'] = df['T8'].dt.total_seconds()
df['T9'] = df['T9'].dt.total_seconds()
df['T10'] = df['T10'].dt.total_seconds()
df['T11'] = df['T11'].dt.total_seconds()
df['T12'] = df['T12'].dt.total_seconds()

df.drop(['retweet_graph', 'reply_graph', 'retweet_graph_with_unknown'], axis=1).to_csv(
    f"sample_graph_features_with_unknown.csv", index=False)
