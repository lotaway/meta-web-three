<template>
  <div class="app-container">
    <el-tabs v-model="activeTab">
      <!-- Trace Records Tab -->
      <el-tab-pane :label="t('mes.traceability.recordList')" name="records">
        <div class="filter-container">
          <el-input v-model="listQuery.traceCode" :placeholder="t('mes.traceability.traceCodePlaceholder')"
            class="filter-item" style="width: 160px" @keyup.enter="handleFilter" />
          <el-input v-model="listQuery.batchNo" :placeholder="t('mes.traceability.batchNoPlaceholder')"
            class="filter-item" style="width: 160px" @keyup.enter="handleFilter" />
          <el-input v-model="listQuery.productCode" :placeholder="t('mes.traceability.productCodePlaceholder') || t('mes.processRoute.productCode')"
            class="filter-item" style="width: 160px" @keyup.enter="handleFilter" />
          <el-input v-model="listQuery.sn" :placeholder="t('mes.traceability.snPlaceholder')"
            class="filter-item" style="width: 160px" @keyup.enter="handleFilter" />
          <el-button class="filter-item" type="primary" :icon="Search" @click="handleFilter">
            {{ t('common.query') }}
          </el-button>
          <el-button class="filter-item" type="primary" :icon="Plus" @click="handleCreate">
            {{ t('mes.traceability.create') }}
          </el-button>
        </div>

        <el-table v-loading="listLoading" :data="filteredRecordList" border style="width: 100%">
          <el-table-column type="expand">
            <template #default="{ row }">
              <div v-if="row.relations && row.relations.length > 0" style="padding: 12px;">
                <h4 style="margin-bottom: 8px;">{{ t('mes.traceability.recordList') }} ({{ row.relations.length }})</h4>
                <el-table :data="row.relations" size="small" border>
                  <el-table-column :label="t('mes.traceability.relatedCode')" prop="relatedCode" min-width="120" />
                  <el-table-column :label="t('mes.traceability.traceType')" prop="relatedType" width="100">
                    <template #default="{ row: rel }">
                      {{ t(`mes.traceability.traceType${rel.relatedType}`) }}
                    </template>
                  </el-table-column>
                  <el-table-column :label="t('mes.traceability.relationType')" prop="relationType" width="80">
                    <template #default="{ row: rel }">
                      <el-tag :type="getRelationTagType(rel.relationType)" size="small">
                        {{ t(`mes.traceability.relationType${rel.relationType}`) }}
                      </el-tag>
                    </template>
                  </el-table-column>
                  <el-table-column :label="t('mes.traceability.quantity')" prop="quantity" width="60" />
                </el-table>
              </div>
              <el-empty v-else :description="t('mes.traceability.noRecords')" />
            </template>
          </el-table-column>
          <el-table-column :label="t('common.id')" prop="id" width="60" />
          <el-table-column :label="t('mes.traceability.traceCode')" prop="traceCode" width="140" />
          <el-table-column :label="t('mes.traceability.traceType')" prop="traceType" width="90">
            <template #default="{ row }">
              {{ t(`mes.traceability.traceType${row.traceType}`) }}
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.traceability.batchNo')" prop="batchNo" width="120" />
          <el-table-column :label="t('mes.traceability.sn')" prop="sn" width="120" />
          <el-table-column :label="t('mes.traceability.productCode')" prop="productCode" width="120" />
          <el-table-column :label="t('mes.traceability.source')" prop="source" width="100">
            <template #default="{ row }">
              {{ row.source ? t(`mes.traceability.source${row.source}`) : '-' }}
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.traceability.createdAt')" width="140">
            <template #default="{ row }">
              {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
            </template>
          </el-table-column>
          <el-table-column :label="t('common.operations')" width="160" fixed="right">
            <template #default="{ row }">
              <el-button type="primary" link @click="handleForwardTrace(row as TraceRecord)">
                {{ t('mes.traceability.forwardTrace') }}
              </el-button>
              <el-button type="danger" link @click="handleDelete(row as TraceRecord)">
                {{ t('common.delete') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <!-- Trace Chain Tab -->
      <el-tab-pane :label="t('mes.traceability.traceChain')" name="chain">
        <div class="filter-container">
          <el-input v-model="chainQuery.traceCode" :placeholder="t('mes.traceability.traceCodePlaceholder')"
            class="filter-item" style="width: 200px" @keyup.enter="handleChainQuery" />
          <el-button class="filter-item" type="primary" :icon="Search" @click="handleChainQuery">
            {{ t('common.query') }}
          </el-button>
          <el-button class="filter-item" type="success" @click="handleForwardChain">
            {{ t('mes.traceability.forwardTrace') }}
          </el-button>
          <el-button class="filter-item" type="warning" @click="handleBackwardChain">
            {{ t('mes.traceability.backwardTrace') }}
          </el-button>
          <el-button class="filter-item" type="primary" @click="handleFullChain">
            {{ t('mes.traceability.fullChain') }}
          </el-button>
        </div>

        <el-alert v-if="chainError" :title="chainError" type="error" show-icon closable
          style="margin-bottom: 16px;" @close="chainError = ''" />

        <div v-loading="chainLoading">
          <!-- Root Node -->
          <el-card v-if="chainResult.root" class="chain-card" shadow="hover">
            <template #header>
              <span>
                <el-tag type="danger" size="small" style="margin-right: 8px;">
                  {{ t('mes.traceability.rootNode') }}
                </el-tag>
                {{ chainResult.root.traceCode }}
              </span>
            </template>
            <el-descriptions :column="3" size="small" border>
              <el-descriptions-item :label="t('mes.traceability.traceType')">
                {{ t(`mes.traceability.traceType${chainResult.root.traceType}`) }}
              </el-descriptions-item>
              <el-descriptions-item :label="t('mes.traceability.batchNo')">
                {{ chainResult.root.batchNo || '-' }}
              </el-descriptions-item>
              <el-descriptions-item :label="t('mes.traceability.productCode')">
                {{ chainResult.root.productCode || '-' }}
              </el-descriptions-item>
              <el-descriptions-item :label="t('mes.traceability.sn')">
                {{ chainResult.root.sn || '-' }}
              </el-descriptions-item>
              <el-descriptions-item :label="t('mes.traceability.source')">
                {{ chainResult.root.source ? t(`mes.traceability.source${chainResult.root.source}`) : '-' }}
              </el-descriptions-item>
              <el-descriptions-item :label="t('mes.traceability.createdAt')">
                {{ chainResult.root.createdAt ? formatDateTime(chainResult.root.createdAt) : '-' }}
              </el-descriptions-item>
            </el-descriptions>
          </el-card>

          <!-- Forward Path -->
          <el-card v-if="chainResult.forwardPath && chainResult.forwardPath.length > 0" class="chain-card" shadow="hover">
            <template #header>
              <span>
                <el-tag type="success" size="small" style="margin-right: 8px;">
                  {{ t('mes.traceability.forwardPath') }}
                </el-tag>
                ({{ chainResult.forwardPath.length }} {{ t('mes.traceability.nodeCount') }})
              </span>
            </template>
            <el-table :data="chainResult.forwardPath" size="small" border style="width: 100%">
              <el-table-column type="index" width="40" />
              <el-table-column :label="t('mes.traceability.traceCode')" prop="traceCode" min-width="120" />
              <el-table-column :label="t('mes.traceability.traceType')" prop="traceType" width="90">
                <template #default="{ row }">
                  <el-tag size="small">{{ t(`mes.traceability.traceType${row.traceType}`) }}</el-tag>
                </template>
              </el-table-column>
              <el-table-column :label="t('mes.traceability.batchNo')" prop="batchNo" width="110" />
              <el-table-column :label="t('mes.traceability.productCode')" prop="productCode" width="110" />
              <el-table-column :label="t('mes.traceability.sn')" prop="sn" width="110" />
              <el-table-column :label="t('mes.traceability.createdAt')" width="130">
                <template #default="{ row }">
                  {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
                </template>
              </el-table-column>
            </el-table>
          </el-card>

          <!-- Backward Path -->
          <el-card v-if="chainResult.backwardPath && chainResult.backwardPath.length > 0" class="chain-card" shadow="hover">
            <template #header>
              <span>
                <el-tag type="warning" size="small" style="margin-right: 8px;">
                  {{ t('mes.traceability.backwardPath') }}
                </el-tag>
                ({{ chainResult.backwardPath.length }} {{ t('mes.traceability.nodeCount') }})
              </span>
            </template>
            <el-table :data="chainResult.backwardPath" size="small" border style="width: 100%">
              <el-table-column type="index" width="40" />
              <el-table-column :label="t('mes.traceability.traceCode')" prop="traceCode" min-width="120" />
              <el-table-column :label="t('mes.traceability.traceType')" prop="traceType" width="90">
                <template #default="{ row }">
                  <el-tag size="small">{{ t(`mes.traceability.traceType${row.traceType}`) }}</el-tag>
                </template>
              </el-table-column>
              <el-table-column :label="t('mes.traceability.batchNo')" prop="batchNo" width="110" />
              <el-table-column :label="t('mes.traceability.productCode')" prop="productCode" width="110" />
              <el-table-column :label="t('mes.traceability.sn')" prop="sn" width="110" />
              <el-table-column :label="t('mes.traceability.createdAt')" width="130">
                <template #default="{ row }">
                  {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
                </template>
              </el-table-column>
            </el-table>
          </el-card>

          <!-- Forward trace result (linear list from domain service) -->
          <el-card v-if="forwardList && forwardList.length > 0 && !chainResult.root" class="chain-card" shadow="hover">
            <template #header>
              <span>
                <el-tag type="success" size="small" style="margin-right: 8px;">
                  {{ t('mes.traceability.forwardTrace') }}
                </el-tag>
                ({{ forwardList.length }} {{ t('mes.traceability.nodeCount') }})
              </span>
            </template>
            <el-table :data="forwardList" size="small" border style="width: 100%">
              <el-table-column type="index" width="40" />
              <el-table-column :label="t('mes.traceability.traceCode')" prop="traceCode" min-width="120" />
              <el-table-column :label="t('mes.traceability.traceType')" prop="traceType" width="90">
                <template #default="{ row }">
                  <el-tag size="small">{{ t(`mes.traceability.traceType${row.traceType}`) }}</el-tag>
                </template>
              </el-table-column>
              <el-table-column :label="t('mes.traceability.batchNo')" prop="batchNo" width="110" />
              <el-table-column :label="t('mes.traceability.productCode')" prop="productCode" width="110" />
              <el-table-column :label="t('mes.traceability.createdAt')" width="130">
                <template #default="{ row }">
                  {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
                </template>
              </el-table-column>
            </el-table>
          </el-card>

          <!-- Backward trace result -->
          <el-card v-if="backwardList && backwardList.length > 0 && !chainResult.root" class="chain-card" shadow="hover">
            <template #header>
              <span>
                <el-tag type="warning" size="small" style="margin-right: 8px;">
                  {{ t('mes.traceability.backwardTrace') }}
                </el-tag>
                ({{ backwardList.length }} {{ t('mes.traceability.nodeCount') }})
              </span>
            </template>
            <el-table :data="backwardList" size="small" border style="width: 100%">
              <el-table-column type="index" width="40" />
              <el-table-column :label="t('mes.traceability.traceCode')" prop="traceCode" min-width="120" />
              <el-table-column :label="t('mes.traceability.traceType')" prop="traceType" width="90">
                <template #default="{ row }">
                  <el-tag size="small">{{ t(`mes.traceability.traceType${row.traceType}`) }}</el-tag>
                </template>
              </el-table-column>
              <el-table-column :label="t('mes.traceability.batchNo')" prop="batchNo" width="110" />
              <el-table-column :label="t('mes.traceability.productCode')" prop="productCode" width="110" />
              <el-table-column :label="t('mes.traceability.createdAt')" width="130">
                <template #default="{ row }">
                  {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
                </template>
              </el-table-column>
            </el-table>
          </el-card>

          <el-empty v-if="!chainResult.root && !forwardList.length && !backwardList.length && !chainLoading"
            :description="t('mes.traceability.noRecords')" />
        </div>
      </el-tab-pane>
    </el-tabs>

    <!-- Create Dialog -->
    <el-dialog :title="t('mes.traceability.create')" v-model="createDialogVisible" width="550px">
      <el-form :model="createForm" label-width="110px">
        <el-form-item :label="t('mes.traceability.traceCode')" :required="true">
          <el-input v-model="createForm.traceCode" />
        </el-form-item>
        <el-row :gutter="12">
          <el-col :span="12">
            <el-form-item :label="t('mes.traceability.traceType')" :required="true">
              <el-select v-model="createForm.traceType" style="width: 100%">
                <el-option v-for="tt in traceTypeOptions" :key="tt.value" :label="tt.label" :value="tt.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('mes.traceability.source')">
              <el-select v-model="createForm.source" style="width: 100%" clearable>
                <el-option v-for="s in sourceOptions" :key="s.value" :label="s.label" :value="s.value" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="12">
          <el-col :span="12">
            <el-form-item :label="t('mes.traceability.productCode')">
              <el-input v-model="createForm.productCode" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('mes.traceability.batchNo')">
              <el-input v-model="createForm.batchNo" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="12">
          <el-col :span="12">
            <el-form-item :label="t('mes.traceability.sn')">
              <el-input v-model="createForm.sn" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('mes.traceability.workOrderNo')">
              <el-input v-model="createForm.workOrderNo" />
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="createDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="createSubmitting" @click="submitCreate">
          {{ t('common.confirm') }}
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { Search, Plus } from '@element-plus/icons-vue'
import { useI18n } from 'vue-i18n'
import type { TraceRecord } from '@/apis/traceability-mes'
import { useTraceability } from './useTraceability'

const { t } = useI18n()

const {
  activeTab,
  listLoading,
  chainLoading,
  listQuery,
  filteredRecordList,
  chainQuery,
  chainResult,
  forwardList,
  backwardList,
  chainError,
  createDialogVisible,
  createSubmitting,
  createForm,
  traceTypeOptions,
  sourceOptions,
  getRelationTagType,
  formatDateTime,
  getList,
  handleFilter,
  handleCreate,
  submitCreate,
  handleDelete,
  handleForwardTrace,
  handleChainQuery,
  handleForwardChain,
  handleBackwardChain,
  handleFullChain
} = useTraceability()
</script>

<style scoped>
.filter-container {
  padding-bottom: 16px;
}
.filter-item {
  margin-right: 8px;
  vertical-align: top;
}
.chain-card {
  margin-bottom: 16px;
}
</style>
