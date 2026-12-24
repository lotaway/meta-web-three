package com.metawebthree.finance.infrastructure.persistence.converter;

import com.metawebthree.finance.domain.entity.cash.BankReconciliation;
import com.metawebthree.finance.domain.entity.cash.CashFlowForecast;
import com.metawebthree.finance.domain.entity.cash.CashPlan;
import com.metawebthree.finance.domain.entity.cash.CashPlanLine;
import com.metawebthree.finance.domain.entity.cash.CashTransfer;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.BankReconciliationDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.BankReconciliationItemDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashFlowForecastDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashFlowForecastItemDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashPlanDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashPlanLineDO;
import com.metawebthree.finance.infrastructure.persistence.dataobject.cash.CashTransferDO;
import org.springframework.stereotype.Component;

@Component
public class CashManagementConverter {

    public CashPlan toEntity(CashPlanDO data) {
        if (data == null) return null;
        CashPlan entity = new CashPlan();
        entity.setId(data.getId());
        entity.setPlanCode(data.getPlanCode());
        entity.setPlanName(data.getPlanName());
        entity.setType(data.getType() != null ? CashPlan.CashPlanType.valueOf(data.getType()) : null);
        entity.setPeriod(data.getPeriod());
        entity.setStartDate(data.getStartDate());
        entity.setEndDate(data.getEndDate());
        entity.setStatus(data.getStatus() != null ? CashPlan.CashPlanStatus.valueOf(data.getStatus()) : null);
        entity.setTotalAmount(data.getTotalAmount());
        entity.setInflowAmount(data.getInflowAmount());
        entity.setOutflowAmount(data.getOutflowAmount());
        entity.setCurrency(data.getCurrency());
        entity.setDepartmentId(data.getDepartmentId());
        entity.setDepartmentName(data.getDepartmentName());
        entity.setCreatedBy(data.getCreatedBy());
        entity.setCreatorName(data.getCreatorName());
        entity.setCreatedAt(data.getCreatedAt());
        entity.setUpdatedAt(data.getUpdatedAt());
        entity.setApprovedBy(data.getApprovedBy());
        entity.setApproverName(data.getApproverName());
        entity.setApprovedAt(data.getApprovedAt());
        entity.setRemark(data.getRemark());
        return entity;
    }

    public CashPlanDO toDO(CashPlan entity) {
        if (entity == null) return null;
        CashPlanDO data = new CashPlanDO();
        data.setId(entity.getId());
        data.setPlanCode(entity.getPlanCode());
        data.setPlanName(entity.getPlanName());
        data.setType(entity.getType() != null ? entity.getType().name() : null);
        data.setPeriod(entity.getPeriod());
        data.setStartDate(entity.getStartDate());
        data.setEndDate(entity.getEndDate());
        data.setStatus(entity.getStatus() != null ? entity.getStatus().name() : null);
        data.setTotalAmount(entity.getTotalAmount());
        data.setInflowAmount(entity.getInflowAmount());
        data.setOutflowAmount(entity.getOutflowAmount());
        data.setCurrency(entity.getCurrency());
        data.setDepartmentId(entity.getDepartmentId());
        data.setDepartmentName(entity.getDepartmentName());
        data.setCreatedBy(entity.getCreatedBy());
        data.setCreatorName(entity.getCreatorName());
        data.setCreatedAt(entity.getCreatedAt());
        data.setUpdatedAt(entity.getUpdatedAt());
        data.setApprovedBy(entity.getApprovedBy());
        data.setApproverName(entity.getApproverName());
        data.setApprovedAt(entity.getApprovedAt());
        data.setRemark(entity.getRemark());
        return data;
    }

    public CashPlanLine toEntity(CashPlanLineDO data) {
        if (data == null) return null;
        CashPlanLine entity = new CashPlanLine();
        entity.setId(data.getId());
        entity.setCashPlanId(data.getCashPlanId());
        entity.setCategoryCode(data.getCategoryCode());
        entity.setCategoryName(data.getCategoryName());
        entity.setFlowDirection(data.getFlowDirection() != null
                ? CashPlanLine.CashFlowDirection.valueOf(data.getFlowDirection()) : null);
        entity.setPlannedAmount(data.getPlannedAmount());
        entity.setActualAmount(data.getActualAmount());
        entity.setPlannedDate(data.getPlannedDate());
        entity.setSort(data.getSort());
        entity.setRemark(data.getRemark());
        return entity;
    }

    public CashPlanLineDO toDO(CashPlanLine entity) {
        if (entity == null) return null;
        CashPlanLineDO data = new CashPlanLineDO();
        data.setId(entity.getId());
        data.setCashPlanId(entity.getCashPlanId());
        data.setCategoryCode(entity.getCategoryCode());
        data.setCategoryName(entity.getCategoryName());
        data.setFlowDirection(entity.getFlowDirection() != null ? entity.getFlowDirection().name() : null);
        data.setPlannedAmount(entity.getPlannedAmount());
        data.setActualAmount(entity.getActualAmount());
        data.setPlannedDate(entity.getPlannedDate());
        data.setSort(entity.getSort());
        data.setRemark(entity.getRemark());
        return data;
    }

    public CashTransfer toEntity(CashTransferDO data) {
        if (data == null) return null;
        CashTransfer entity = new CashTransfer();
        entity.setId(data.getId());
        entity.setTransferNo(data.getTransferNo());
        entity.setFromAccountId(data.getFromAccountId());
        entity.setFromAccountName(data.getFromAccountName());
        entity.setToAccountId(data.getToAccountId());
        entity.setToAccountName(data.getToAccountName());
        entity.setAmount(data.getAmount());
        entity.setCurrency(data.getCurrency());
        entity.setStatus(data.getStatus() != null ? CashTransfer.CashTransferStatus.valueOf(data.getStatus()) : null);
        entity.setType(data.getType() != null ? CashTransfer.CashTransferType.valueOf(data.getType()) : null);
        entity.setPurpose(data.getPurpose());
        entity.setTransferDate(data.getTransferDate());
        entity.setRemark(data.getRemark());
        entity.setCreatedBy(data.getCreatedBy());
        entity.setCreatorName(data.getCreatorName());
        entity.setCreatedAt(data.getCreatedAt());
        entity.setUpdatedAt(data.getUpdatedAt());
        entity.setApprovedAt(data.getApprovedAt());
        entity.setApprovedBy(data.getApprovedBy());
        entity.setApproverName(data.getApproverName());
        entity.setExecutedAt(data.getExecutedAt());
        entity.setExecutorName(data.getExecutorName());
        return entity;
    }

    public CashTransferDO toDO(CashTransfer entity) {
        if (entity == null) return null;
        CashTransferDO data = new CashTransferDO();
        data.setId(entity.getId());
        data.setTransferNo(entity.getTransferNo());
        data.setFromAccountId(entity.getFromAccountId());
        data.setFromAccountName(entity.getFromAccountName());
        data.setToAccountId(entity.getToAccountId());
        data.setToAccountName(entity.getToAccountName());
        data.setAmount(entity.getAmount());
        data.setCurrency(entity.getCurrency());
        data.setStatus(entity.getStatus() != null ? entity.getStatus().name() : null);
        data.setType(entity.getType() != null ? entity.getType().name() : null);
        data.setPurpose(entity.getPurpose());
        data.setTransferDate(entity.getTransferDate());
        data.setRemark(entity.getRemark());
        data.setCreatedBy(entity.getCreatedBy());
        data.setCreatorName(entity.getCreatorName());
        data.setCreatedAt(entity.getCreatedAt());
        data.setUpdatedAt(entity.getUpdatedAt());
        data.setApprovedAt(entity.getApprovedAt());
        data.setApprovedBy(entity.getApprovedBy());
        data.setApproverName(entity.getApproverName());
        data.setExecutedAt(entity.getExecutedAt());
        data.setExecutorName(entity.getExecutorName());
        return data;
    }

    public BankReconciliation toEntity(BankReconciliationDO data) {
        if (data == null) return null;
        BankReconciliation entity = new BankReconciliation();
        entity.setId(data.getId());
        entity.setReconciliationNo(data.getReconciliationNo());
        entity.setBankAccountId(data.getBankAccountId());
        entity.setBankAccountName(data.getBankAccountName());
        entity.setBankName(data.getBankName());
        entity.setStatementDate(data.getStatementDate());
        entity.setStatementEndDate(data.getStatementEndDate());
        entity.setBankBalance(data.getBankBalance());
        entity.setBookBalance(data.getBookBalance());
        entity.setVariance(data.getDifference());
        entity.setStatus(data.getStatus() != null
                ? BankReconciliation.ReconciliationStatus.valueOf(data.getStatus()) : null);
        entity.setRemark(data.getRemark());
        entity.setCreatedBy(data.getCreatedBy());
        entity.setCreatorName(data.getCreatorName());
        entity.setCreatedAt(data.getCreatedAt());
        entity.setUpdatedAt(data.getUpdatedAt());
        entity.setApprovedBy(data.getApprovedBy());
        entity.setApproverName(data.getApproverName());
        entity.setApprovedAt(data.getApprovedAt());
        return entity;
    }

    public BankReconciliationDO toDO(BankReconciliation entity) {
        if (entity == null) return null;
        BankReconciliationDO data = new BankReconciliationDO();
        data.setId(entity.getId());
        data.setReconciliationNo(entity.getReconciliationNo());
        data.setBankAccountId(entity.getBankAccountId());
        data.setBankAccountName(entity.getBankAccountName());
        data.setBankName(entity.getBankName());
        data.setStatementDate(entity.getStatementDate());
        data.setStatementEndDate(entity.getStatementEndDate());
        data.setBankBalance(entity.getBankBalance());
        data.setBookBalance(entity.getBookBalance());
        data.setDifference(entity.getVariance());
        data.setStatus(entity.getStatus() != null ? entity.getStatus().name() : null);
        data.setRemark(entity.getRemark());
        data.setCreatedBy(entity.getCreatedBy());
        data.setCreatorName(entity.getCreatorName());
        data.setCreatedAt(entity.getCreatedAt());
        data.setUpdatedAt(entity.getUpdatedAt());
        data.setApprovedBy(entity.getApprovedBy());
        data.setApproverName(entity.getApproverName());
        data.setApprovedAt(entity.getApprovedAt());
        return data;
    }

    public BankReconciliation.ReconciliationItem toEntity(BankReconciliationItemDO data) {
        if (data == null) return null;
        BankReconciliation.ReconciliationItem entity = new BankReconciliation.ReconciliationItem();
        entity.setId(data.getId());
        entity.setReconciliationId(data.getReconciliationId());
        entity.setItemType(data.getItemType());
        entity.setItemNo(data.getItemNo());
        entity.setItemDate(data.getItemDate());
        entity.setBankAmount(data.getBankAmount());
        entity.setBookAmount(data.getBookAmount());
        entity.setAmount(data.getAmount());
        entity.setReconciliationStatus(data.getReconciliationStatus() != null
                ? BankReconciliation.ReconciliationItem.ReconciliationItemStatus.valueOf(data.getReconciliationStatus()) : null);
        entity.setDescription(data.getDescription());
        entity.setRemark(data.getRemark());
        return entity;
    }

    public BankReconciliationItemDO toDO(BankReconciliation.ReconciliationItem entity) {
        if (entity == null) return null;
        BankReconciliationItemDO data = new BankReconciliationItemDO();
        data.setId(entity.getId());
        data.setReconciliationId(entity.getReconciliationId());
        data.setItemType(entity.getItemType());
        data.setItemNo(entity.getItemNo());
        data.setItemDate(entity.getItemDate());
        data.setBankAmount(entity.getBankAmount());
        data.setBookAmount(entity.getBookAmount());
        data.setAmount(entity.getAmount());
        data.setReconciliationStatus(entity.getReconciliationStatus() != null ? entity.getReconciliationStatus().name() : null);
        data.setDescription(entity.getDescription());
        data.setRemark(entity.getRemark());
        return data;
    }

    public CashFlowForecast toEntity(CashFlowForecastDO data) {
        if (data == null) return null;
        CashFlowForecast entity = new CashFlowForecast();
        entity.setId(data.getId());
        entity.setForecastNo(data.getForecastNo());
        entity.setVersionGroupId(data.getVersionGroupId());
        entity.setVersionNumber(data.getVersionNumber());
        entity.setPreviousVersionId(data.getPreviousVersionId());
        entity.setForecastDate(data.getForecastDate());
        entity.setStartDate(data.getStartDate());
        entity.setEndDate(data.getEndDate());
        entity.setCurrency(data.getCurrency());
        entity.setOpeningBalance(data.getOpeningBalance());
        entity.setRemark(data.getRemark());
        entity.setCreatedBy(data.getCreatedBy());
        entity.setCreatorName(data.getCreatorName());
        entity.setCreatedAt(data.getCreatedAt());
        entity.setUpdatedAt(data.getUpdatedAt());
        return entity;
    }

    public CashFlowForecastDO toDO(CashFlowForecast entity) {
        if (entity == null) return null;
        CashFlowForecastDO data = new CashFlowForecastDO();
        data.setId(entity.getId());
        data.setForecastNo(entity.getForecastNo());
        data.setVersionGroupId(entity.getVersionGroupId());
        data.setVersionNumber(entity.getVersionNumber());
        data.setPreviousVersionId(entity.getPreviousVersionId());
        data.setForecastDate(entity.getForecastDate());
        data.setStartDate(entity.getStartDate());
        data.setEndDate(entity.getEndDate());
        data.setCurrency(entity.getCurrency());
        data.setOpeningBalance(entity.getOpeningBalance());
        data.setRemark(entity.getRemark());
        data.setCreatedBy(entity.getCreatedBy());
        data.setCreatorName(entity.getCreatorName());
        data.setCreatedAt(entity.getCreatedAt());
        data.setUpdatedAt(entity.getUpdatedAt());
        return data;
    }

    public CashFlowForecast.ForecastItem toEntity(CashFlowForecastItemDO data) {
        if (data == null) return null;
        CashFlowForecast.ForecastItem entity = new CashFlowForecast.ForecastItem();
        entity.setId(data.getId());
        entity.setForecastId(data.getForecastId());
        entity.setCategoryCode(data.getCategoryCode());
        entity.setCategoryName(data.getCategoryName());
        entity.setFlowDirection(data.getFlowDirection() != null
                ? CashFlowForecast.ForecastItem.FlowDirection.valueOf(data.getFlowDirection()) : null);
        entity.setAmount(data.getAmount());
        entity.setPredictedDate(data.getPredictedDate());
        entity.setDescription(data.getDescription());
        entity.setConfidenceLevel(data.getConfidenceLevel());
        entity.setRemark(data.getRemark());
        return entity;
    }

    public CashFlowForecastItemDO toDO(CashFlowForecast.ForecastItem entity) {
        if (entity == null) return null;
        CashFlowForecastItemDO data = new CashFlowForecastItemDO();
        data.setId(entity.getId());
        data.setForecastId(entity.getForecastId());
        data.setCategoryCode(entity.getCategoryCode());
        data.setCategoryName(entity.getCategoryName());
        data.setFlowDirection(entity.getFlowDirection() != null ? entity.getFlowDirection().name() : null);
        data.setAmount(entity.getAmount());
        data.setPredictedDate(entity.getPredictedDate());
        data.setDescription(entity.getDescription());
        data.setConfidenceLevel(entity.getConfidenceLevel());
        data.setRemark(entity.getRemark());
        return data;
    }
}
