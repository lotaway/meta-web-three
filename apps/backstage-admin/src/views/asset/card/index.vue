<script setup lang="ts">
import type { FixedAsset } from '@/apis/asset'
import { t } from '@/locales'
import { useAssetCard } from './useAssetCard'

const {
  loading,
  statsLoading,
  dialogVisible,
  transferDialogVisible,
  dialogTitle,
  statistics,
  pagedAssetList,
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
  getDepreciationMethodLabel,
  loadStatistics,
  loadData,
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
} = useAssetCard()
</script>

<template>
  <div class="asset-card-container">
    <!-- Statistics Cards -->
    <el-row :gutter="20" class="stats-row">
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('asset.totalAssets') }}</div>
            <div class="stat-value">{{ statistics.totalCount }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('asset.originalValue') }}</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalOriginalValue) }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('asset.netValue') }}</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalNetValue) }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :span="6">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-content">
            <div class="stat-label">{{ t('asset.accumulatedDepreciation') }}</div>
            <div class="stat-value">¥{{ formatMoney(statistics.totalAccumulatedDepreciation) }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <!-- Search Bar -->
    <el-card class="search-card">
      <el-form :model="searchParams" inline>
        <el-form-item :label="t('asset.status')">
          <el-select v-model="searchParams.status"  :placeholder="t('asset.selectStatus')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('asset.category')">
          <el-select v-model="searchParams.category"  :placeholder="t('asset.selectCategory')" clearable>
            <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">{{ t('asset.search') }}</el-button>
          <el-button @click="handleReset">{{ t('asset.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <!-- Action Bar -->
    <el-card class="table-card">
      <div class="table-header">
        <el-button type="primary" @click="handleAdd">{{ t('asset.addAsset') }}</el-button>
      </div>

      <!-- Table -->
      <el-table :data="pagedAssetList" v-loading="loading" stripe>
        <el-table-column prop="assetCode" :label="t('asset.assetCode')" width="120" />
        <el-table-column prop="assetName" :label="t('asset.assetName')" min-width="150" />
        <el-table-column prop="assetCategory" :label="t('asset.category')" width="130">
          <template #default="{ row }">
            <el-tag>{{ categoryOptions.find(c => c.value === row.assetCategory)?.label || row.assetCategory }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="originalValue" :label="t('asset.originalValue')" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.originalValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="accumulatedDepreciation" :label="t('asset.accumulated')" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.accumulatedDepreciation) }}
          </template>
        </el-table-column>
        <el-table-column prop="netValue" :label="t('asset.netValue')" width="130" align="right">
          <template #default="{ row }">
            ¥{{ formatMoney(row.netValue) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" :label="t('asset.status')" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ getStatusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="departmentName" :label="t('asset.department')" width="120" />
        <el-table-column prop="location" :label="t('asset.location')" width="120" />
        <el-table-column :label="t('asset.actions')" width="180" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" link @click="handleEdit(row as FixedAsset)">{{ t('asset.edit') }}</el-button>
            <el-button type="warning" link @click="handleTransfer(row as FixedAsset)" :disabled="row.status === 'DISPOSED'">{{ t('asset.transfer') }}</el-button>
            <el-button type="danger" link @click="handleDelete(row as FixedAsset)" :disabled="row.status === 'DISPOSED'">{{ t('asset.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      <!-- Pagination -->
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

    <!-- Add/Edit Dialog -->
    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="800px" destroy-on-close>
      <el-form ref="formRef" :model="formData" :rules="rules" label-width="140px">
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item :label="t('asset.assetCode')" prop="assetCode">
              <el-input v-model="formData.assetCode"  :placeholder="t('asset.enterAssetCode')" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('asset.assetName')" prop="assetName">
              <el-input v-model="formData.assetName"  :placeholder="t('asset.enterAssetName')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item :label="t('asset.category')" prop="assetCategory">
              <el-select v-model="formData.assetCategory"  :placeholder="t('asset.selectCategory')">
                <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('asset.specification')">
              <el-input v-model="formData.specification"  :placeholder="t('asset.enterSpecification')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item :label="t('asset.model')">
              <el-input v-model="formData.model"  :placeholder="t('asset.enterModel')" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('asset.serialNumber')">
              <el-input v-model="formData.serialNumber"  :placeholder="t('asset.enterSerialNumber')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item :label="t('asset.purchaseDate')" prop="purchaseDate">
              <el-date-picker v-model="formData.purchaseDate" type="date"  :placeholder="t('asset.selectDate')" value-format="YYYY-MM-DD" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('asset.originalValue')" prop="originalValue">
              <el-input-number v-model="formData.originalValue" :min="0" :precision="2" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item :label="t('asset.residualValue')">
              <el-input-number v-model="formData.residualValue" :min="0" :precision="2" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('asset.usefulLifeYears')" prop="usefulLife">
              <el-input-number v-model="formData.usefulLife" :min="1" :max="50" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item :label="t('asset.depreciationMethod')" prop="depreciationMethod">
              <el-select v-model="formData.depreciationMethod"  :placeholder="t('asset.selectMethod')" style="width: 100%">
                <el-option v-for="item in depreciationMethodOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('asset.departmentName')">
              <el-input v-model="formData.departmentName"  :placeholder="t('asset.enterDepartmentName')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="12">
            <el-form-item :label="t('asset.location')">
              <el-input v-model="formData.location"  :placeholder="t('asset.enterLocation')" />
            </el-form-item>
          </el-col>
          <el-col :span="12">
            <el-form-item :label="t('asset.custodian')">
              <el-input v-model="formData.custodian"  :placeholder="t('asset.enterCustodian')" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :span="24">
            <el-form-item :label="t('asset.remark')">
              <el-input v-model="formData.remark" type="textarea" :rows="2"  :placeholder="t('asset.enterRemark')" />
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="cancelDialog">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="submitForm">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>

    <!-- Transfer Dialog -->
    <el-dialog v-model="transferDialogVisible" :title="t('asset.transferTitle')" width="500px" destroy-on-close>
      <el-form ref="transferFormRef" :model="transferForm" label-width="140px">
        <el-form-item :label="t('asset.newDepartmentId')">
          <el-input-number v-model="transferForm.newDepartmentId" :min="0" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('asset.newDepartmentName')">
          <el-input v-model="transferForm.newDepartmentName"  :placeholder="t('asset.enterDepartmentName')" />
        </el-form-item>
        <el-form-item :label="t('asset.newLocation')">
          <el-input v-model="transferForm.newLocation"  :placeholder="t('asset.enterLocation')" />
        </el-form-item>
        <el-form-item :label="t('asset.newCustodian')">
          <el-input v-model="transferForm.newCustodian"  :placeholder="t('asset.enterCustodian')" />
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