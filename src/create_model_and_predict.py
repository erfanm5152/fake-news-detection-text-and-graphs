import datetime
import json
import os

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.optim as optim
from imblearn.over_sampling import RandomOverSampler
from networkx.readwrite import json_graph
from sklearn import preprocessing, svm
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, \
    confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset

from util import constants
from util.util import tweet_node


def set_random_seed(random_seed: int):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(random_seed)


def construct_tweet_node_from_json(json_data):
    new_graph = json_graph.tree_graph(json_data)
    root_node = [node for node, in_degree in nx.DiGraph.in_degree(new_graph).items() if in_degree == 0][0]
    node_id_obj_dict = dict()
    dfs_node_construction_helper(root_node, new_graph, set(), node_id_obj_dict)
    return node_id_obj_dict[root_node]


def dfs_node_construction_helper(node_id, graph: nx.DiGraph, visited: set, node_id_obj_dict: dict):
    if node_id in visited:
        return None

    visited.add(node_id)

    tweet_node_obj = construct_tweet_node_from_nx_node(node_id, graph)

    node_id_obj_dict[node_id] = tweet_node_obj

    for neighbor_node_id in graph.successors(node_id):
        if neighbor_node_id not in visited:
            dfs_node_construction_helper(neighbor_node_id, graph, visited, node_id_obj_dict)
            add_node_object_edge(node_id, neighbor_node_id, node_id_obj_dict)


def add_node_object_edge(parent_node_id: int, child_node_id: int, node_id_obj_dict: dict):
    parent_node = node_id_obj_dict[parent_node_id]
    child_node = node_id_obj_dict[child_node_id]

    if child_node.node_type == constants.RETWEET_NODE:
        parent_node.add_retweet_child(child_node)
    elif child_node.node_type == constants.REPLY_NODE:
        parent_node.add_reply_child(child_node)
    else:
        # news node add both retweet and reply edge
        parent_node.add_retweet_child(child_node)
        parent_node.add_reply_child(child_node)


def construct_tweet_node_from_nx_node(node_id, graph: nx.DiGraph):
    return tweet_node(tweet_id=graph.node[node_id]['tweet_id'],
                      created_time=graph.node[node_id]['time'],
                      node_type=graph.node[node_id]['type'],
                      user_id=graph.node[node_id]['user'],
                      botometer_score=graph.node[node_id].get('bot_score', None),
                      sentiment=graph.node[node_id].get('sentiment', None))


def get_dataset_sample_ids(news_source, news_label, dataset_dir="data/sample_ids"):
    sample_list = []
    with open("{}/{}_{}_ids_list.txt".format(dataset_dir, news_source, news_label)) as file:
        for id in file:
            sample_list.append(id.strip())

    return sample_list


def load_from_nx_graphs(dataset_dir: str, news_source: str, news_label: str):
    tweet_node_objects = []

    news_dataset_dir = "{}/{}_{}".format(dataset_dir, news_source, news_label)

    for sample_id in get_dataset_sample_ids(news_source, news_label, "data/sample_ids"):
        with open("{}/{}.json".format(news_dataset_dir, sample_id)) as file:
            tweet_node_objects.append(construct_tweet_node_from_json(json.load(file)))

    return tweet_node_objects


def load_networkx_graphs(dataset_dir: str, news_source: str, news_label: str):
    news_dataset_dir = "{}/{}_{}".format(dataset_dir, news_source, news_label)

    news_samples = []

    for news_file in os.listdir(news_dataset_dir):
        with open("{}/{}".format(news_dataset_dir, news_file)) as file:
            news_samples.append(json_graph.tree_graph(json.load(file)))

    return news_samples


def load_dataset(dataset_dir: str, news_source: str):
    fake_news_samples = load_networkx_graphs(dataset_dir, news_source, "fake")
    real_news_samples = load_networkx_graphs(dataset_dir, news_source, "real")

    return fake_news_samples, real_news_samples


def change_type(graph):
    type_dict = {1: "خبر", 2: "توییت", 3: "ریتوییت", 4: "پاسخ"}
    for node in graph.nodes():
        graph.nodes()[node]['type'] = type_dict[graph.nodes()[node]['type']]
    return graph


def rename_news_node(graph):
    for node in graph.nodes():
        if graph.nodes()[node]['type'] == "خبر":
            G = nx.relabel_nodes(graph, {node: "خبر"})
            break

    return G


def set_news_time(graph):
    node_times = []

    for node in graph.nodes():
        if graph.nodes()[node]['type'] != "خبر":
            node_times.append(graph.nodes()[node]['time'])

    graph.nodes()["خبر"]['time'] = min(node_times)


def change_time_type(graph):
    for node in graph.nodes():
        graph.nodes()[node]['time'] = pd.to_datetime(datetime.datetime.fromtimestamp(graph.nodes()[node]['time']))


def draw_graph(graph, weight_on=False):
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
        "خبر": "black"
    }

    node_trace.text = [str(node) + '\n' + str(graph.nodes()[node]['time']) for node in graph.nodes()]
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

    fig.show()


def remove_nodes_with_type(G, remove_type):
    nodes_to_remove = [node for node, attr in G.nodes(data=True) if 'type' in attr and attr['type'] == remove_type]
    new_graph = G.copy()
    for node in nodes_to_remove:
        parent = list(new_graph.predecessors(node))[0]
        children = list(new_graph.successors(node))
        for child in children:
            new_graph.add_edge(parent, child)

        new_graph.remove_node(node)
    return new_graph


def modify_graph(G, type_graph):
    """
    برای اینکه گراف ها شبیه گراف اخبار فارسی شوند
    برای درخت کلان، ریتوییت های یک مسیر را به فرزند توییت مرتبط با آن تبدیل میکند.
    برای درخت خرد، پاسخ های غیر مستقیم به توییت ها را حذف میکند. (چون برای توییت های فارسی نمیتوانستیم این پاسخ ها را بدست آوریم.)
    """
    source = "خبر"
    new_graph = G.copy()
    if type_graph == "retweet":
        remove_edges = []
        for node in G.nodes():
            depth = nx.shortest_path_length(G, source=source, target=node)
            if depth > 2:
                in_edges = list(new_graph.in_edges(node))
                for edge in in_edges:
                    remove_edges.append(edge)
                parent_depth_1 = None
                for parent in nx.shortest_path(G, source=source, target=node):
                    if nx.shortest_path_length(G, source=source, target=parent) == 1:
                        parent_depth_1 = parent
                        break
                if parent_depth_1:
                    new_graph.add_edge(parent_depth_1, node)
        new_graph.remove_edges_from(remove_edges)

    if type_graph == "reply":
        remove_nodes = []
        for node in G.nodes():
            depth = nx.shortest_path_length(G, source=source, target=node)
            if depth > 2:
                remove_nodes.append(node)
        new_graph.remove_nodes_from(remove_nodes)

    return new_graph


def set_weight(graph):
    time_diff = {}
    for edge in graph.edges():
        time_diff[edge] = abs(graph.nodes()[edge[0]]["time"] - graph.nodes()[edge[1]]["time"])
    nx.set_edge_attributes(graph, time_diff, 'weight')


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
        'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"])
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
        'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"])
    s14_feature = number / number_of_tweets
    return s14_feature


def extract_t1(graph):
    tweet_nodes = [node for node in graph.nodes() if graph.nodes[node]['type'] == 'توییت']
    delta_times = []
    for node in tweet_nodes:
        retweet_delta_times = []
        for retweet in graph[node]:
            if retweet != 'خبر':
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
                                'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"])
    retweets = [graph.nodes[node]['time'] for node in graph.nodes() if graph.nodes[node]['type'] == 'ریتوییت']
    t2_feature = pd.to_timedelta(0)
    if len(retweets) > 0:
        last_retweet_time = max(retweets)
        t2_feature = last_retweet_time - first_tweet_time

    return t2_feature


def extract_t3(graph):
    first_tweet_time = min([graph.nodes[node]['time'] for node in graph.nodes() if
                            graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                                'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"])
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    max_out_degree_node = max(degrees, key=degrees.get)
    t3_feature = graph.nodes[max_out_degree_node]['time'] - first_tweet_time
    return t3_feature


def extract_t4(graph):
    first_tweet_time = min([graph.nodes[node]['time'] for node in graph.nodes() if
                            graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                                'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"])
    last_tweet_time = max([graph.nodes[node]['time'] for node in graph.nodes() if
                           graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                               'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"])
    t4_feature = last_tweet_time - first_tweet_time
    return t4_feature


def extract_t5(graph):
    degrees = dict(nx.degree(graph))
    degrees['خبر'] = 0
    max_out_degree_node = max(degrees,
                              key=degrees.get)  # (به عبارتی درجه خروجی به دست آید) برای کم کردن یال مربوط به وصل شدن به گره خبر
    retweet_delta_times = []
    for retweet in graph[max_out_degree_node]:
        if retweet != 'خبر':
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
        if retweet != 'خبر':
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
            if retweet != 'خبر':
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
            if reply != 'خبر':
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
                          'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"}
    first_tweet = min(timestamp_dict, key=timestamp_dict.get)
    reply_delta_times = []
    for reply in graph[first_tweet]:
        if reply != 'خبر':
            reply_delta_times.append(graph[first_tweet][reply]['weight'])
    t10_feature = pd.to_timedelta(0)
    if len(reply_delta_times) != 0:
        t10_feature = min(reply_delta_times)
    return t10_feature


def extract_t11(graph):
    timestamp_dict = {node: graph.nodes[node]['time'] for node in graph.nodes() if
                      graph.nodes[node]['type'] == 'توییت' or graph.nodes[node][
                          'type'] == "(با توجه به محدوده زمانی انتخاب شده برای دریافت داده ها) توییتی که در داده ها نبوده"}
    first_tweet = min(timestamp_dict, key=timestamp_dict.get)
    reply_delta_times = []
    for reply in graph[first_tweet]:
        if reply != 'خبر':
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
        if reply != 'خبر':
            reply_delta_times.append(graph[max_out_degree_node][reply]['weight'])
    t12_feature = pd.to_timedelta(0)
    if len(reply_delta_times) != 0:
        t12_feature = np.mean(reply_delta_times)
    return t12_feature


def oversample_is_fake(df, x):
    X = df.drop(columns=['is_fake'])
    y = df['is_fake']
    ros = RandomOverSampler(sampling_strategy={0: len(y[y == 0]) * x, 1: len(y[y == 0])}, random_state=42)
    X_res, y_res = ros.fit_resample(X, y)
    df_oversampled = pd.concat([X_res, y_res], axis=1)
    return df_oversampled


def print_metrics(accuracy, precision, recall, f1_score_val):
    print("Accuracy : {}".format(accuracy))
    print("Precision : {}".format(precision))
    print("Recall : {}".format(recall))
    print("F1 : {}".format(f1_score_val))


def get_metrics(target, logits, one_hot_rep=True):
    """
    Two numpy one hot arrays
    :param target:
    :param logits:
    :return:
    """

    if one_hot_rep:
        label = np.argmax(target, axis=1)
        predict = np.argmax(logits, axis=1)
    else:
        label = target
        predict = logits

    accuracy = accuracy_score(label, predict)
    precision = precision_score(label, predict)
    recall = recall_score(label, predict)
    f1_score_val = f1_score(label, predict)

    return accuracy, precision, recall, f1_score_val


def get_classifier_by_name(classifier_name):
    if classifier_name == "GaussianNB":
        return GaussianNB()
    elif classifier_name == "LogisticRegression":
        return LogisticRegression(solver='lbfgs')
    elif classifier_name == "DecisionTreeClassifier":
        return DecisionTreeClassifier()
    elif classifier_name == "RandomForestClassifier":
        return RandomForestClassifier(n_estimators=50, max_depth=5)  # Tested with different to prevent overfit.
    elif classifier_name == "SVM -linear kernel":
        return svm.SVC(kernel='linear')
    elif classifier_name == "KNN":
        return KNeighborsClassifier(n_neighbors=10)  # 0 to 100 ==> 10
    elif classifier_name == "KNN - weight":
        return KNeighborsClassifier(n_neighbors=10, weights="distance")  # 0 to 100 ==> 10
    elif classifier_name == "AdaBoost":
        return AdaBoostClassifier(n_estimators=50, )


def train_model(classifier_name, X_train, X_test, y_train, y_test):
    classifier_clone = get_classifier_by_name(classifier_name)
    classifier_clone.fit(X_train, y_train)

    predicted_output = classifier_clone.predict(X_test)
    # accuracy, precision, recall, f1_score_val = get_metrics(y_test, predicted_output, one_hot_rep=False)
    #
    # print_metrics(accuracy, precision, recall, f1_score_val)
    print(classification_report(y_test, predicted_output, target_names=["real", "fake"]))
    return predicted_output


def draw_confusion_matrix(labels, predictions, title):
    fig = px.imshow(confusion_matrix(labels, predictions), text_auto=True, aspect="auto",
                    labels=dict(x="predicted level", y="true level", color="count"), x=['real', 'fake'],
                    y=['real', 'fake'], width=400, height=300, title=title)
    fig.show()


class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(21, 64)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, 64)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(64, 32)
        self.dropout3 = nn.Dropout(0.5)
        self.fc4 = nn.Linear(32, 32)
        self.dropout4 = nn.Dropout(0.5)
        self.fc5 = nn.Linear(32, 16)
        self.dropout5 = nn.Dropout(0.5)
        self.fc6 = nn.Linear(16, 16)
        self.dropout6 = nn.Dropout(0.5)
        self.fc7 = nn.Linear(16, 8)
        self.dropout7 = nn.Dropout(0.5)
        self.fc8 = nn.Linear(8, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout1(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout2(x)
        x = torch.relu(self.fc3(x))
        x = self.dropout3(x)
        x = torch.relu(self.fc4(x))
        x = self.dropout4(x)
        x = torch.relu(self.fc5(x))
        x = self.dropout5(x)
        x = torch.relu(self.fc6(x))
        x = self.dropout6(x)
        x = torch.relu(self.fc7(x))
        x = self.dropout7(x)
        x = torch.softmax(self.fc8(x), dim=1)
        return x


def calculate_accuracy(labels, outputs):
    temp_labels = labels
    if type(labels) == pd.Series:
        temp_labels = torch.tensor(labels.to_numpy(), dtype=torch.long)
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == temp_labels).sum().item()
    total = temp_labels.size(0)
    accuracy = correct / total
    return accuracy


def predict_samples(model, samples, is_likelihood=True):
    temp_tensor = samples
    if type(samples) == np.ndarray:
        temp_tensor = torch.tensor(samples, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        outputs = model(temp_tensor)
    if is_likelihood:
        return outputs
    else:
        return torch.max(outputs, 1)[-1]


def train_model_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, patience=3, num_epochs=10):
    best_val_loss = float('inf')
    no_improvement_count = 0

    for epoch in range(num_epochs):
        running_loss = 0.0
        running_accuracy = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            accuracy = calculate_accuracy(labels, outputs)
            running_accuracy += accuracy

        val_loss = 0.0
        val_accuracy = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                val_loss += criterion(outputs, labels).item()
                accuracy = calculate_accuracy(labels, outputs)
                val_accuracy += accuracy

        running_loss /= len(train_loader)
        running_accuracy /= len(train_loader)
        val_loss /= len(val_loader)
        val_accuracy /= len(val_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        if no_improvement_count >= patience:
            print(
                f'Epoch {epoch + 1}/{num_epochs}, Loss: {running_loss}, Accuracy: {running_accuracy}, Validation Loss: {val_loss}, Validation Accuracy: {val_accuracy}')
            print(f'Early stopping after {epoch + 1} epochs.')
            break

        print(
            f'Epoch {epoch + 1}/{num_epochs}, Loss: {running_loss}, Accuracy: {running_accuracy}, Validation Loss: {val_loss}, Validation Accuracy: {val_accuracy}')


random_seed = 101
set_random_seed(random_seed)

print("read & prepare data.")
fake_samples_goss, real_samples_goss = load_dataset("data/nx_network_data", "gossipcop")
fake_samples_poli, real_samples_poli = load_dataset("data/nx_network_data", "politifact")
real = real_samples_goss + real_samples_poli
fake = fake_samples_goss + fake_samples_poli
df = pd.concat([pd.DataFrame({"propagation_graph": real_samples_goss, "part": "gossipcop", "is_fake": 0}),
                pd.DataFrame({"propagation_graph": fake_samples_goss, "part": "gossipcop", "is_fake": 1}),
                pd.DataFrame({"propagation_graph": real_samples_poli, "part": "politifact", "is_fake": 0}),
                pd.DataFrame({"propagation_graph": fake_samples_poli, "part": "politifact", "is_fake": 1})],
               ignore_index=True)

df['propagation_graph'] = df['propagation_graph'].apply(change_type)
df['propagation_graph'] = df['propagation_graph'].apply(rename_news_node)
df['propagation_graph'].apply(set_news_time)
df['propagation_graph'].apply(change_time_type)

print("\tcreate retweet and reply graphs.")
df['reply_graph'] = df['propagation_graph'].apply(lambda graph: remove_nodes_with_type(graph, "ریتوییت"))
df['reply_graph'] = df['reply_graph'].apply(lambda graph: modify_graph(graph, "reply"))
df["retweet_graph"] = df['propagation_graph'].apply(lambda graph: remove_nodes_with_type(graph, "پاسخ"))
df["retweet_graph"] = df["retweet_graph"].apply(lambda graph: modify_graph(graph, "retweet"))
df['reply_graph'] = df['reply_graph'].apply(lambda graph: graph.to_undirected())
df["retweet_graph"] = df["retweet_graph"].apply(lambda graph: graph.to_undirected())

df['propagation_graph'].apply(lambda graph: set_weight(graph))
df['reply_graph'].apply(lambda graph: set_weight(graph))
df["retweet_graph"].apply(lambda graph: set_weight(graph))

print("extract features.")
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

print("train model (with oversample on real data for better result on sample data)")
df1 = df.copy()
df = oversample_is_fake(df1, 9)

features = ['S2', 'S3', 'S4', 'S6', 'S7', 'S11', 'S12', 'S13', 'S14', 'T1', 'T2', 'T3', 'T4', 'T5',
            'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12']
X_train, X_test, y_train, y_test = train_test_split(df[features], df['is_fake'], test_size=0.15,
                                                    random_state=random_seed, stratify=df['is_fake'])

scaler = preprocessing.StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

# predicts = train_model("GaussianNB",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"GaussianNB")
#
# predicts = train_model("LogisticRegression",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"LogisticRegression")
#
# predicts = train_model("DecisionTreeClassifier",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"Decision Tree Classifier")
#
# predicts = train_model("RandomForestClassifier",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"Random Forest Classifier")
#
# predicts = train_model("SVM -linear kernel",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"SVM -linear kernel")
#
# predicts = train_model("KNN",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"KNN")
#
# predicts = train_model("KNN - weight",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"KNN - weight")
#
# predicts = train_model("AdaBoost",X_train , X_test ,y_train , y_test)
# draw_confusion_matrix(y_test,predicts,"AdaBoost")


X_train_nn, X_val, y_train_nn, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=random_seed,
                                                        stratify=y_train)

X_train_tensor = torch.tensor(X_train_nn, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_nn.to_numpy(), dtype=torch.long)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.to_numpy(), dtype=torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)

model = NeuralNetwork()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_model_with_early_stopping(model, train_loader, val_loader, criterion, optimizer, patience=7, num_epochs=100)

predicts = predict_samples(model, X_test, is_likelihood=False)
# metrics = get_metrics(y_test,predicts,one_hot_rep=False)
# print_metrics(metrics[0],metrics[1],metrics[2],metrics[3])
print("model result on test data")
print(classification_report(y_test, predicts, target_names=['real', 'fake']))
# draw_confusion_matrix(y_test,predicts,"feed forward nn")

print("model result on sample data")
sample_df = pd.read_csv('sample_graph_features.csv')
# sample_df_with_unknown = pd.read_csv('sample_graph_features_with_unknown.csv')
sample_df_scale = scaler.transform(sample_df[features])
# sample_df_with_unknown_scale = scaler.transform(sample_df_with_unknown)
sample_df['is_fake_predict_graph'] = predict_samples(model, sample_df_scale, is_likelihood=False)
print(classification_report([1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1], sample_df['is_fake_predict_graph'],
                            target_names=["real", "fake"]))
