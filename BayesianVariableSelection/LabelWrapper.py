###################################################################
###### Public Variable Results with Word Labels ###################
###################################################################

import pandas as pd

class LabelWrapper(object):
    def __init__(self, model, feature_names = None):
        """Attach word names to the public results of a selection model.

        Parameter
        =========
        model: selection object exposing feature schema and posterior results
        feature_names: names in full design-matrix order, including the intercept
        """
        schema = model.get_feature_schema()
        if feature_names is None:
            feature_names = schema.get('feature_names')
        if feature_names is None:
            raise ValueError('Provide feature_names in design-matrix order')
        names = pd.Index(feature_names)
        if len(names) != schema['n_features'] or not names.is_unique:
            raise ValueError('feature_names must be unique and match the model schema')
        if names.hasnans:
            raise ValueError('feature_names must not contain missing values')
        self._model = model
        self._feature_names = names.copy(deep = True)

    @property
    def model(self):
        return self._model

    @property
    def feature_names(self):
        return self._feature_names.copy(deep = True)

    @property
    def word_label(self):
        ids = self._model.get_feature_schema()['word_feature_ids']
        return self._feature_names[list(ids)].copy()

    def get_feature_schema(self):
        schema = self._model.get_feature_schema()
        schema['feature_names'] = tuple(self._feature_names)
        return schema

    def initialize(self, *args, **kwargs):
        return self._model.initialize(*args, **kwargs)

    def fit(self, *args, **kwargs):
        return self._model.fit(*args, **kwargs)

    def update(self, *args, **kwargs):
        return self._model.update(*args, **kwargs)

    def drop_draws(self, *args, **kwargs):
        return self._model.drop_draws(*args, **kwargs)

    def posterior_mean(self, attr):
        return self._model.posterior_mean(attr)

    def find_membership(self):
        return self._model.find_membership()

    def get_word_summary(self, seg_no, include_intercept = False):
        result = self._model.get_word_summary(seg_no, include_intercept).copy()
        result.insert(1, 'variable', self._feature_names[result['feature_id'].to_numpy(dtype = int)])
        return result

    def find_correlation_by_seg(self, k, cut = .95, selected_only = True):
        result = self.get_word_summary(k).set_index('variable')
        result = result.rename(columns = {
            'inclusion_probability': 'select_ratio',
            'posterior_mean': 'coef', 'mean_if_selected': 'coef|z=1'
        })
        if selected_only:
            result = result.loc[result['select_ratio'] > cut]
        return result

    def find_group_members(self, seg_no, k = 2, cut = .95):
        result = self._model.get_topic_result(seg_no, k = k, cut = cut)
        return {group: self._feature_names[list(ids)].copy()
                for group, ids in result['groups'].items()}

    def get_topic_result(self, seg_no, k = 2, cut = .95):
        result = self._model.get_topic_result(seg_no, k = k, cut = cut)
        result['word_groups'] = {group: tuple(self._feature_names[list(ids)])
                                 for group, ids in result['groups'].items()}
        return result

    def visualize_topic_seg(self, seg_no, k = 2, cut = .95):
        result = self._model.get_topic_result(seg_no, k = k, cut = cut)
        if len(result['selected_feature_ids']) < 2:
            raise ValueError('A dendrogram needs at least two selected words')
        k = min(k, len(result['selected_feature_ids']))
        fig = self._model.visualize_topic_seg(seg_no, k = k, cut = cut)
        schema = self._model.get_feature_schema()
        if schema['topic_label_kind'] == 'word_index':
            names = self.word_label
            fig.update_xaxes(ticktext = [names[int(j)] for j in fig.layout.xaxis.ticktext])
        return fig

    def diagnose_model(self, sig = .05):
        result = self._model.diagnose_model(sig = sig).copy()
        if self._model.get_feature_schema()['topic_label_kind'] == 'word_index':
            ids = result['variable'].to_numpy(dtype = int)
            result['variable'] = self._feature_names[ids]
        return result

    def export_data(self, copy = True):
        X, y = self._model.export_data(copy = copy)
        X.columns = self._feature_names
        return X, y

    def export_weights(self, copy = True):
        return self._model.export_weights(copy = copy)
