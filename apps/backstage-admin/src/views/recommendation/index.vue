<script setup lang="ts">
import { Search, Plus, Edit, Delete, Refresh, VideoPlay, VideoPause } from '@element-plus/icons-vue'
import { PAGE_SIZE_OPTIONS } from '@/constants'
import type { RecommendationRule } from '@/apis/recommendation'
import { t } from '@/locales'
import { useRecommendationManagement } from './useRecommendationManagement'

const {
  loading,
  statistics,
  activeTab,
  query,
  ruleList,
  ruleTotal,
  dialogVisible,
  dialogTitle,
  ruleForm,
  ruleFormRef,
  editingId,
  sceneOptions,
  ruleTypeOptions,
  statusOptions,
  getStatusTagType,
  getTypeTagType,
  getSceneLabel,
  getTypeLabel,
  getStatusLabel,
  getStatistics,
  getRuleList,
  handleSearch,
  handleReset,
  handleAdd,
  handleEdit,
  handleDelete,
  handleActivate,
  handlePause,
  handleSubmit
} = useRecommendationManagement()
</script>

<template>
  <div class="recommendation-container">

    <el-card class="dashboard-card">
      <div class="dashboard-header">
        <span class="dashboard-title">{{ t('recommendation.dashboardTitle') }}</span>
      </div>
      <el-row :gutter="20">
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box">
            <div class="metric-value">{{ statistics.totalRules }}</div>
            <div class="metric-label">{{ t('recommendation.totalRules') }}</div>
          </div>
        </el-col>
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box active">
            <div class="metric-value">{{ statistics.activeRules }}</div>
            <div class="metric-label">{{ t('recommendation.activeRules') }}</div>
          </div>
        </el-col>
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box">
            <div class="metric-value">{{ statistics.totalRecommendations }}</div>
            <div class="metric-label">{{ t('recommendation.totalRecommendations') }}</div>
          </div>
        </el-col>
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box">
            <div class="metric-value">{{ statistics.totalClicks }}</div>
            <div class="metric-label">{{ t('recommendation.totalClicks') }}</div>
          </div>
        </el-col>
      </el-row>
      <el-row :gutter="20" class="second-row">
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box">
            <div class="metric-value">{{ statistics.totalConversions }}</div>
            <div class="metric-label">{{ t('recommendation.totalConversions') }}</div>
          </div>
        </el-col>
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box highlight">
            <div class="metric-value">{{ statistics.avgClickThroughRate }}%</div>
            <div class="metric-label">{{ t('recommendation.avgClickThroughRate') }}</div>
          </div>
        </el-col>
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box highlight">
            <div class="metric-value">{{ statistics.avgConversionRate }}%</div>
            <div class="metric-label">{{ t('recommendation.avgConversionRate') }}</div>
          </div>
        </el-col>
        <el-col :xs="24" :sm="12" :md="6">
          <div class="metric-box">
            <div class="metric-value">
              <el-tag v-if="statistics.avgClickThroughRate > 3.5" type="success">{{ t('recommendation.good') }}</el-tag>
              <el-tag v-else-if="statistics.avgClickThroughRate > 1.5" type="warning">{{ t('recommendation.normal') }}</el-tag>
              <el-tag v-else type="danger">{{ t('recommendation.low') }}</el-tag>
            </div>
            <div class="metric-label">{{ t('recommendation.ctrHealth') }}</div>
          </div>
        </el-col>
      </el-row>
    </el-card>

    <el-row :gutter="20" class="distribution-row">
      <el-col :xs="24" :md="12">
        <el-card class="distribution-card">
          <template #header>
            <span>{{ t('recommendation.sceneDistribution') }}</span>
          </template>
          <div class="distribution-list">
            <div v-for="(count, scene) in statistics.sceneDistribution" :key="scene" class="dist-item">
              <span class="dist-label">{{ scene }}</span>
              <el-progress :percentage="Math.round(count / Math.max(...Object.values(statistics.sceneDistribution)) * 100)" :stroke-width="16" />
              <span class="dist-count">{{ count }}</span>
            </div>
            <div v-if="Object.keys(statistics.sceneDistribution).length === 0" class="empty-hint">{{ t('recommendation.noData') }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :md="12">
        <el-card class="distribution-card">
          <template #header>
            <span>{{ t('recommendation.algorithmDistribution') }}</span>
          </template>
          <div class="distribution-list">
            <div v-for="(count, algo) in statistics.algorithmDistribution" :key="algo" class="dist-item">
              <span class="dist-label">{{ algo }}</span>
              <el-progress :percentage="Math.round(count / Math.max(...Object.values(statistics.algorithmDistribution)) * 100)" :stroke-width="16" />
              <span class="dist-count">{{ count }}</span>
            </div>
            <div v-if="Object.keys(statistics.algorithmDistribution).length === 0" class="empty-hint">{{ t('recommendation.noData') }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="section-card">
      <el-tabs v-model="activeTab">
        <el-tab-pane :label="t('recommendation.ruleManagement')" name="rules">

          <el-form :inline="true" :model="query" class="search-form">
            <el-form-item :label="t('recommendation.ruleName')">
              <el-input v-model="query.ruleName" :placeholder="t('recommendation.ruleNamePlaceholder')" clearable />
            </el-form-item>
            <el-form-item :label="t('recommendation.scene')">
              <el-select v-model="query.scene" :placeholder="t('recommendation.selectScene')" clearable>
                <el-option v-for="item in sceneOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item :label="t('recommendation.status')">
              <el-select v-model="query.status" :placeholder="t('recommendation.selectStatus')" clearable>
                <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item>
              <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
              <el-button :icon="Refresh" @click="handleReset">{{ t('common.reset') }}</el-button>
              <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('recommendation.addRule') }}</el-button>
            </el-form-item>
          </el-form>

          <el-table :data="ruleList" v-loading="loading" stripe>
            <el-table-column prop="id" :label="t('common.id')" width="60" />
            <el-table-column prop="ruleName" :label="t('recommendation.ruleName')" width="150" />
            <el-table-column prop="scene" :label="t('recommendation.scene')" width="120" />
            <el-table-column prop="type" :label="t('recommendation.type')" width="120">
              <template #default="{ row }">
                <el-tag :type="getTypeTagType(row.type as string)">
                  {{ getTypeLabel(row.type) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="status" :label="t('recommendation.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusTagType(row.status as string)">
                  {{ getStatusLabel(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="priority" :label="t('recommendation.priority')" width="70" />
            <el-table-column prop="maxItems" :label="t('recommendation.maxItems')" width="80" />
            <el-table-column prop="boostFactor" :label="t('recommendation.boostFactor')" width="90" />
            <el-table-column prop="conditions" :label="t('recommendation.conditions')" min-width="140" show-overflow-tooltip />
            <el-table-column :label="t('recommendation.actions')" width="180" fixed="right">
              <template #default="{ row }">
                <el-button link type="primary" size="small" @click="handleEdit(row as RecommendationRule)">{{ t('common.edit') }}</el-button>
                <el-button v-if="row.status === 'DRAFT' || row.status === 'PAUSED'" link type="success" size="small" @click="handleActivate(row as RecommendationRule)">
                  <el-icon><VideoPlay /></el-icon>
                </el-button>
                <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="handlePause(row as RecommendationRule)">
                  <el-icon><VideoPause /></el-icon>
                </el-button>
                <el-button link type="danger" size="small" @click="handleDelete(row as RecommendationRule)">
                  <el-icon><Delete /></el-icon>
                </el-button>
              </template>
            </el-table-column>
          </el-table>
          <el-pagination
            v-model:current-page="query.pageNum"
            v-model:page-size="query.pageSize"
            :page-sizes="PAGE_SIZE_OPTIONS"
            :total="ruleTotal"
            layout="total, sizes, prev, pager, next, jumper"
            @size-change="getRuleList"
            @current-change="getRuleList"
            class="pagination"
          />
        </el-tab-pane>
      </el-tabs>
    </el-card>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="min(600px, calc(100vw - 32px))">
      <el-form ref="ruleFormRef" :model="ruleForm" label-width="120px">
        <el-form-item :label="t('recommendation.ruleName')" required>
          <el-input v-model="ruleForm.ruleName" :placeholder="t('recommendation.enterRuleName')" />
        </el-form-item>
        <el-form-item :label="t('recommendation.scene')" required>
          <el-select v-model="ruleForm.scene" :placeholder="t('recommendation.selectScene')">
            <el-option v-for="item in sceneOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('recommendation.type')" required>
          <el-select v-model="ruleForm.type" :placeholder="t('recommendation.selectType')">
            <el-option v-for="item in ruleTypeOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('recommendation.priority')">
          <el-input-number v-model="ruleForm.priority" :min="0" :max="100" />
        </el-form-item>
        <el-form-item :label="t('recommendation.maxItems')">
          <el-input-number v-model="ruleForm.maxItems" :min="1" :max="100" />
        </el-form-item>
        <el-form-item :label="t('recommendation.boostFactor')">
          <el-input-number v-model="ruleForm.boostFactor" :min="0.1" :max="10" :step="0.1" :precision="1" />
        </el-form-item>
        <el-form-item :label="t('recommendation.conditions')">
          <el-input v-model="ruleForm.conditions" type="textarea" :rows="3" :placeholder="t('recommendation.enterConditions')" />
        </el-form-item>
        <el-form-item :label="t('recommendation.exclusions')">
          <el-input v-model="ruleForm.exclusions" type="textarea" :rows="3" :placeholder="t('recommendation.enterExclusions')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="handleSubmit">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.recommendation-container {
  padding: 20px;
}

.dashboard-card {
  margin-bottom: 20px;
}

.dashboard-header {
  margin-bottom: 16px;
}

.dashboard-title {
  font-size: 18px;
  font-weight: 600;
}

.metric-box {
  text-align: center;
  padding: 12px 0;
  border-right: 1px solid #ebeef5;
}

.metric-box.active {
  border-top: 3px solid #67c23a;
  padding-top: 9px;
}

.metric-box.highlight {
  border-top: 3px solid #409eff;
  padding-top: 9px;
}

.metric-value {
  font-size: 26px;
  font-weight: bold;
  color: #303133;
}

.metric-label {
  font-size: 13px;
  color: #909399;
  margin-top: 5px;
}

.second-row {
  margin-top: 16px;
}

.distribution-row {
  margin-bottom: 20px;
}

.distribution-card {
  margin-bottom: 20px;
}

.distribution-list {
  padding: 0 4px;
}

.dist-item {
  display: flex;
  align-items: center;
  margin-bottom: 12px;
  gap: 12px;
}

.dist-label {
  width: 140px;
  font-size: 13px;
  font-weight: 500;
  white-space: nowrap;
}

.dist-count {
  width: 40px;
  text-align: right;
  font-size: 13px;
  color: #606266;
}

.empty-hint {
  text-align: center;
  color: #c0c4cc;
  padding: 20px;
  font-size: 14px;
}

.section-card {
  margin-bottom: 20px;
}

.search-form {
  margin-bottom: 16px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>
