"""
@file: dataloader.py
@date: 2023/12/11 16:50
@desc:
"""
import copy
import gzip
import os
import pickle
import random
import time

from torch.utils.data import DataLoader
from tqdm import tqdm

from utils import *


def read_data(target_building_name, file_path):
    # load raw_data
    df = pd.read_csv(file_path)
    df = df.loc[:, ['timestamp', target_building_name]]
    df.columns = ['time', 'load']
    df.sort_values('time', inplace=True)
    df.reset_index(drop=True, inplace=True)

    # fill in missing val and build original table
    df = build_original_table(df=df)
    df = fill_value_into_null(df=df)

    # normalize
    df, load_min, load_max, = normalize(df=df)

    # one_hot time feature and weekday feature
    time_feature = []
    weekday_feature = []
    for i in range(df.shape[0]):
        time_feature_i = str(df.loc[i, :]['time']).split(' ')[-1]
        weekday_feature_i = time.strptime(str(df.loc[i, :]['time']), "%Y-%m-%d %H:%M:%S").tm_wday
        time_feature.append(time_feature_i)
        weekday_feature.append(weekday_feature_i)
    df['time_feature'] = np.array(time_feature)
    df['weekday_feature'] = np.array(weekday_feature)
    df = one_hot(df, 'time_feature')
    df = one_hot(df, 'weekday_feature')

    # separate into daily unit
    sep_point = search_daily_separation_point(df)
    df = df.loc[sep_point: sep_point + (df.shape[0] - sep_point) // 24 * 24 - 1, :]
    df.reset_index(drop=True, inplace=True)

    return df


def get_training_data_from_a_building(target_building_name, deployed_model, device, args):
    import time
    start_time = time.time()

    # get df
    df = read_data(target_building_name, args)

    # run LF model on the data stream, record update request and different versions of the model
    initial_model = copy.deepcopy(deployed_model)
    update_index_list, update_model_list = [], []
    for i in range(df.shape[0] // args.min_length_of_chunk_in_data_stream):
        # the data should come in chunk by chunk
        df_stream = df.loc[i * args.min_length_of_chunk_in_data_stream: (
                                                                                i + 1) * args.min_length_of_chunk_in_data_stream - 1, :].copy()
        df_stream.reset_index(drop=True, inplace=True)
        X, Y = get_train_xy(df_stream, 24)
        stream_dataloader = get_train_loader(X, Y, args)

        # the model checks whether it needs to update at this time
        update_flag = deployed_model.check_update_flag(stream_dataloader, device, args)
        if update_flag:
            # if updated, record the index of this update and the associated version of model
            deployed_model.update(stream_dataloader, device, args)
            update_index_list.append((i + 1) * args.min_length_of_chunk_in_data_stream)
            update_model_list.append(copy.deepcopy(deployed_model))

    # costruct training set and validation set for each update request
    training_list_for_each_update = []
    for i in range(len(update_index_list)):
        model_before_update = initial_model if i == 0 else update_model_list[i - 1]
        model_after_update = update_model_list[i]

        df_train = df.loc[: update_index_list[i], :].copy() if i == 0 \
            else df.loc[update_index_list[i - 1]: update_index_list[i], :].copy()
        df_train.reset_index(drop=True, inplace=True)

        df_val = df.loc[update_index_list[i]:, :].copy() if i == len(update_index_list) - 1 \
            else df.loc[update_index_list[i]: update_index_list[i + 1], :].copy()
        df_val.reset_index(drop=True, inplace=True)

        if df_train.shape[0] <= 0 or df_val.shape[0] <= 0:
            continue
        training_list_for_each_update.append([df_train, df_val, model_before_update, model_after_update])

    end_time = time.time()
    print('Time', end_time - start_time)
    exit()

    return df, training_list_for_each_update


def get_inference_data_from_a_building(target_building_name, args):
    # get df
    df = read_data(target_building_name, args)

    # divide data into a stream of chunks
    data_stream_list = []
    for i in range(df.shape[0] // args.min_length_of_chunk_in_data_stream):
        df_stream = df.loc[i * args.min_length_of_chunk_in_data_stream: (
                                                                                i + 1) * args.min_length_of_chunk_in_data_stream - 1, :].copy()
        df_stream.reset_index(drop=True, inplace=True)
        data_stream_list.append(df_stream)
    return df, data_stream_list


def get_data_from_genome(deployed_model, device, args):
    # Get the whole dataset containing 557 buildings from Genome
    if not os.path.exists(f'{args.tmp_data_dir}/train_test_building_name_list.pkl'):
        df = pd.read_csv(f'{args.load_data_dir}')
        building_name_list = []
        for building_name in list(df.columns[1:]):
            if building_name.split('_')[0] in args.selected_site_list and building_name.split('_')[
                1] in args.selected_category_list:
                load_trace = df.loc[:, building_name]
                nan_count = np.isnan(load_trace).sum()
                nan_ratio = nan_count / load_trace.shape[0]
                if nan_ratio <= 0.03:
                    building_name_list.append(building_name)
        random.seed(42)

        # Split into training set and testing set
        train_building_name_list = random.sample(building_name_list, int(args.train_ratio * len(building_name_list)))
        test_building_name_list = np.setdiff1d(building_name_list, train_building_name_list, assume_unique=True)
        with gzip.open(f'{args.tmp_data_dir}/train_test_building_name_list.pkl', 'wb') as w:
            pickle.dump([train_building_name_list, test_building_name_list], w)
    else:
        with gzip.open(f'{args.tmp_data_dir}/train_test_building_name_list.pkl', 'rb') as r:
            train_building_name_list, test_building_name_list = pickle.load(r)

    # Construct AugPlug training dataset
    update_flag = False  # note: modify update flag
    train_dict_save_name = f'{args.tmp_data_dir}/train_dict_{args.model_structure_name}_{args.when_to_update[0]}_{str(args.when_to_update[1])}' \
                           f'_{args.how_to_update}_{args.min_length_of_chunk_in_data_stream}.pkl'
    if not os.path.exists(train_dict_save_name) or update_flag:
        train_dict = {}
        for building_name in tqdm(train_building_name_list):
            df, training_list_for_each_update = get_training_data_from_a_building(building_name,
                                                                                  copy.deepcopy(deployed_model), device,
                                                                                  args)
            train_dict.update({building_name: [df, training_list_for_each_update]})
        with gzip.open(train_dict_save_name, 'wb') as w:
            pickle.dump(train_dict, w)
    else:
        with gzip.open(train_dict_save_name, 'rb') as r:
            train_dict = pickle.load(r)

    # Construct AugPlug testing dataset
    update_flag = False  # note: modify update flag
    test_dict_save_name = f'{args.tmp_data_dir}/test_dict_{args.min_length_of_chunk_in_data_stream}.pkl'
    if not os.path.exists(test_dict_save_name) or update_flag:
        test_dict = {}
        for building_name in tqdm(test_building_name_list):
            df, data_stream_list = get_inference_data_from_a_building(building_name, args)
            test_dict.update({building_name: [df, data_stream_list]})
        with gzip.open(test_dict_save_name, 'wb') as w:
            pickle.dump(test_dict, w)
    else:
        with gzip.open(test_dict_save_name, 'rb') as r:
            test_dict = pickle.load(r)

    return train_dict, test_dict


def get_train_loader(X, Y, args):
    train_loader = DataLoader(LoadDataset(X, Y), batch_size=args.batch_size, shuffle=True)
    return train_loader


def get_val_loader(X, Y, args):
    val_loader = DataLoader(LoadDataset(X, Y), batch_size=args.batch_size, shuffle=False)
    return val_loader


def extract_dataset(file_path, saved_path):
    df = pd.read_csv(file_path)
    building_name_list = []
    for building_name in list(df.columns[1:]):
        if building_name.split('_')[0] in ['Fox'] and building_name.split('_')[1] in ['education']:
            load_trace = df.loc[:, building_name]
            nan_count = np.isnan(load_trace).sum()
            nan_ratio = nan_count / load_trace.shape[0]
            if nan_ratio <= 0.03:
                building_name_list.append(building_name)

    for target_building_name in building_name_list:
        df = read_data(target_building_name, file_path)
        df.to_csv(f'{saved_path}/{target_building_name}.csv')


if __name__ == '__main__':
    # file_path = './data/raw/Genome/electricity_cleaned.csv'
    # saved_path = './data/processed/Genome'
    # extract_dataset(file_path, saved_path)

    folder = './data/processed/Genome/'

    all_X = []
    all_Y = []

    for file_name in os.listdir(folder):
        if file_name.endswith('.csv'):
            print(f"{file_name}")
            file_path = os.path.join(folder, file_name)
            df = pd.read_csv(file_path)
            X, Y = get_val_xy(df, 24)
            all_X.append(X)
            all_Y.append(Y)

    combined_X = np.concatenate(all_X, axis=0)
    combined_Y = np.concatenate(all_Y, axis=0)
    print(f"X shape: {combined_X.shape}")
    print(f"Y shape: {combined_Y.shape}")

    save_dir = './dataset'
    data_dict = {
        'X': combined_X,
        'Y': combined_Y
    }

    with open(os.path.join(save_dir, 'Fox_education_load_nor_24h.pkl'), 'wb') as f:
        pickle.dump(data_dict, f)