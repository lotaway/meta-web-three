<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import type { FixedAsset } from '@/apis/asset'
import { useAssetCardManagement } from './useAssetCardManagement'

const { t } = useI18n()

const {
  loading,
  statsLoading,
  dialogVisible,
  transferDialogVisible,
  dialogTitle,
  statistics,
  paginatedAssetList,
  total,
  currentPage,
  pageSize,
  searchParams,
  formData,
  transferForm,
  rules,
  formRef,
  transferFormRef,
  statusOptions,
  categoryOptions,
  depreciationMethodOptions,
  formatMoney,
  getStatusLabel,
  getStatusType,
  handleSearch,
  handleReset,
  handlePageChange,
  handleSizeChange,
  handleAdd,
  handleEdit,
  handleDelete,
  handleTransfer,
  submitForm,
  submitTransfer,
  cancelDialog
} = useAssetCardManagement()
</script>

<template>
  <div class="asset-card-container">

    <el-row :gutter="20" class="stats-row" v-loading="statsLoading">
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetCard.statistics.totalAssets') }}</div>
            <div class="stat-value">{{ statistics.totalCount }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetCard.statistics.originalValue') }}</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalOriginalValue) }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetCard.statistics.netValue') }}</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalNetValue) }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('assetCard.statistics.accumulatedDepreciation') }}</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalAccumulatedDepreciation) }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="search-card">
      <el-form :model="searchParams" inline>
        <el-form-item :label="t('assetCard.status')">
          <el-select v-model="searchParams.status" :placeholder="t('assetCard.selectStatus')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('assetCard.category')">
          <el-select v-model="searchParams.category" :placeholder="t('assetCard.selectCategory')" clearable>
            <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="table-header">
        <el-button type="primary" @click="handleAdd">{{ t('assetCard.addTitle') }}</el-button>
      </div>

      <el-table :data="paginatedAssetList" v-loading="loading" stripe>
        <el-table-column prop="assetCode" :label="t('assetCard.assetCode')" width="120" />
        <el-table-column prop="assetName" :label="t('assetCard.assetName')" min-width="150" />
        <el-table-column prop="assetCategory" :label="t('assetCard.category')" width="130">
          <template #default="{ row }">
            <el-tag>{{ categoryOptions.find(c => c.value === row.assetCategory)?.label || row.assetCategory }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="originalValue" :label="t('assetCard.originalValue')" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.originalValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="accumulatedDepreciation" :label="t('assetCard.accumulatedDepreciation')" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.accumulatedDepreciation) }}
          </template>
        </el-table-column>
        <el-table-column prop="netValue" :label="t('assetCard.netValue')" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.netValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" :label="t('assetCard.status')" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ getStatusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="departmentName" :label="t('assetCard.department')" width="120" />
        <el-table-column prop="location" :label="t('assetCard.location')" width="120" />
        <el-table-column :label="t('assetCard.actions')" width="180" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" link @click="handleEdit(row as FixedAsset)">{{ t('assetCard.edit') }}</el-button>
            <el-button type="warning" link @click="handleTransfer(row as FixedAsset)" :disabled="row.status === 'DISPOSED'">{{ t('assetCard.transfer') }}</el-button>
            <el-button type="danger" link @click="handleDelete(row as FixedAsset)" :disabled="row.status === 'DISPOSED'">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination
        v-model:current-page="currentPage"
        v-model:page-size="pageSize"
        :total="total"
        :page-sizes="[10, 20, 50, 100]"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="handlePageChange"
        @size-change="handleSizeChange"
        class="pagination"
      />
    </el-card>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="min(800px, calc(100vw - 32px))" destroy-on-close>
      <el-form ref="formRef" :model="formData" :rules="rules" label-width="140px">
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.assetCode')" prop="assetCode">
              <el-input v-model="formData.assetCode" :placeholder="t('assetCard.enterAssetCode')" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.assetName')" prop="assetName">
              <el-input v-model="formData.assetName" :placeholder="t('assetCard.enterAssetName')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.category')" prop="assetCategory">
              <el-select v-model="formData.assetCategory" :placeholder="t('assetCard.selectCategory')">
                <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.specification')">
              <el-input v-model="formData.specification" :placeholder="t('assetCard.enterSpecification')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.model')">
              <el-input v-model="formData.model" :placeholder="t('assetCard.enterModel')" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.serialNumber')">
              <el-input v-model="formData.serialNumber" :placeholder="t('assetCard.enterSerialNumber')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.purchaseDate')" prop="purchaseDate">
              <el-date-picker v-model="formData.purchaseDate" type="date" :placeholder="t('assetCard.selectPurchaseDate')" value-format="YYYY-MM-DD" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.originalValue')" prop="originalValue">
              <el-input-number v-model="formData.originalValue" :min="0" :precision="2" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.residualValue')">
              <el-input-number v-model="formData.residualValue" :min="0" :precision="2" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.usefulLife')" prop="usefulLife">
              <el-input-number v-model="formData.usefulLife" :min="1" :max="50" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.depreciationMethod')" prop="depreciationMethod">
              <el-select v-model="formData.depreciationMethod" :placeholder="t('assetCard.selectDepreciationMethod')" style="width: 100%">
                <el-option v-for="item in depreciationMethodOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.departmentName')">
              <el-input v-model="formData.departmentName" :placeholder="t('assetCard.enterDepartmentName')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.location')">
              <el-input v-model="formData.location" :placeholder="t('assetCard.enterLocation')" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('assetCard.custodian')">
              <el-input v-model="formData.custodian" :placeholder="t('assetCard.enterCustodian')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="24">
            <el-form-item :label="t('assetCard.remark')">
              <el-input v-model="formData.remark" type="textarea" :rows="2" :placeholder="t('assetCard.enterRemark')" />
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="cancelDialog">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="submitForm">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="transferDialogVisible" :title="t('assetCard.transferTitle')" width="min(500px, calc(100vw - 32px))" destroy-on-close>
      <el-form ref="transferFormRef" :model="transferForm" label-width="140px">
        <el-form-item :label="t('assetCard.newDepartmentId')">
          <el-input-number v-model="transferForm.newDepartmentId" :min="0" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('assetCard.newDepartmentName')">
          <el-input v-model="transferForm.newDepartmentName" :placeholder="t('assetCard.enterDepartmentName')" />
        </el-form-item>
        <el-form-item :label="t('assetCard.newLocation')">
          <el-input v-model="transferForm.newLocation" :placeholder="t('assetCard.enterLocation')" />
        </el-form-item>
        <el-form-item :label="t('assetCard.newCustodian')">
          <el-input v-model="transferForm.newCustodian" :placeholder="t('assetCard.enterCustodian')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="transferDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="submitTransfer">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.asset-card-container {
  padding: 20px;
}

.stats-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-content {
  padding: 10px;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-bottom: 8px;
}

.stat-value {
  font-size: 24px;
  font-weight: bold;
  color: #303133;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.table-header {
  margin-bottom: 15px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>
