package com.metawebthree.commission.application;

import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import org.springframework.transaction.annotation.Transactional;

import com.metawebthree.commission.domain.CommissionAccount;
import com.metawebthree.commission.domain.CommissionConfig;
import com.metawebthree.commission.domain.CommissionRecord;
import com.metawebthree.commission.domain.CommissionRecordStatus;
import com.metawebthree.commission.domain.CommissionRelation;
import com.metawebthree.commission.domain.ports.CommissionAccountStore;
import com.metawebthree.commission.domain.ports.CommissionRecordStore;
import com.metawebthree.commission.domain.ports.CommissionRelationStore;

public class CommissionCommandService {
    private final CommissionRelationStore relationStore;
    private final CommissionRecordStore recordStore;
    private final CommissionAccountStore accountStore;
    private final CommissionConfigProvider configProvider;
    private final TimeProvider timeProvider;

    public CommissionCommandService(CommissionRelationStore relationStore,
            CommissionRecordStore recordStore,
            CommissionAccountStore accountStore,
            CommissionConfigProvider configProvider,
            TimeProvider timeProvider) {
        this.relationStore = relationStore;
        this.recordStore = recordStore;
        this.accountStore = accountStore;
        this.configProvider = configProvider;
        this.timeProvider = timeProvider;
    }

    @Transactional
    public void bindRelation(Long userId, Long parentUserId) {
        validateRelationInput(userId, parentUserId);
        CommissionRelation existing = relationStore.findByUserId(userId);
        ensureRelationNotChanged(existing, parentUserId);
        if (existing != null) {
            return;
        }
        CommissionRelation record = buildRelation(userId, parentUserId);
        relationStore.save(record);
    }

    @Transactional
    public void calculateForOrder(Long orderId, Long userId, BigDecimal payAmount, LocalDateTime availableAt) {
        validateOrderInput(orderId, userId, payAmount, availableAt);
        ensureOrderNotCalculated(orderId);
        CommissionConfig config = configProvider.getConfig();
        List<Long> uplines = loadUplines(userId, config.getMaxLevels());
        createCommissionRecords(orderId, userId, payAmount, availableAt, uplines, config);
    }

    @Transactional
    public boolean createDirectReward(Long orderId, Long userId, Long fromUserId, BigDecimal amount,
            String businessKey, String sourceType) {
        if (orderId == null || orderId <= 0 || userId == null || userId <= 0
                || fromUserId == null || fromUserId <= 0 || amount == null || amount.signum() <= 0
                || businessKey == null || businessKey.isBlank() || businessKey.length() > 128
                || sourceType == null || !List.of("SHARE_REWARD", "DISTRIBUTION").contains(sourceType)) {
            throw new IllegalArgumentException("invalid direct commission reward input");
        }
        CommissionRecord existing = recordStore.findByBusinessKey(businessKey);
        if (existing != null) {
            boolean same = Objects.equals(existing.getOrderId(), orderId)
                    && Objects.equals(existing.getUserId(), userId)
                    && Objects.equals(existing.getFromUserId(), fromUserId)
                    && existing.getAmount() != null
                    && existing.getAmount().compareTo(amount) == 0
                    && Objects.equals(existing.getSourceType(), sourceType);
            if (!same || CommissionRecordStatus.CANCELED.name().equals(existing.getStatus())) {
                throw new IllegalStateException("commission business key already exists with conflicting or cancelled data");
            }
            return true;
        }

        LocalDateTime now = timeProvider.now();
        CommissionRecord record = new CommissionRecord();
        record.setOrderId(orderId);
        record.setUserId(userId);
        record.setFromUserId(fromUserId);
        record.setLevel(0);
        record.setBusinessKey(businessKey);
        record.setSourceType(sourceType);
        record.setAmount(amount);
        record.setStatus(CommissionRecordStatus.PENDING.name());
        record.setAvailableAt(now.plusDays(configProvider.getConfig().getReturnWindowDays()));
        record.setCreatedAt(now);
        record.setUpdatedAt(now);
        recordStore.save(record);
        increaseFrozen(userId, amount, now);
        return false;
    }

    @Transactional
    public boolean cancelDirectReward(String businessKey) {
        if (businessKey == null || businessKey.isBlank()) {
            throw new IllegalArgumentException("business key is required");
        }
        CommissionRecord record = recordStore.findByBusinessKey(businessKey);
        if (record == null) {
            throw new IllegalArgumentException("commission reward not found");
        }
        if (CommissionRecordStatus.CANCELED.name().equals(record.getStatus())) {
            return true;
        }
        LocalDateTime now = timeProvider.now();
        if (recordStore.updateStatus(record.getId(), record.getStatus(),
                CommissionRecordStatus.CANCELED.name(), now)) {
            adjustAccountForCancel(record, now);
            return false;
        }
        CommissionRecord latest = recordStore.findByBusinessKey(businessKey);
        if (latest != null && CommissionRecordStatus.CANCELED.name().equals(latest.getStatus())) {
            return true;
        }
        throw new IllegalStateException("commission reward cancellation did not complete");
    }

    @Transactional
    public void settleBefore(LocalDateTime executeBefore) {
        validateTime(executeBefore);
        List<CommissionRecord> records = recordStore.findPendingBefore(executeBefore);
        for (CommissionRecord record : records) {
            settleRecord(record);
        }
    }

    @Transactional
    public void cancelByOrderId(Long orderId) {
        validateOrderId(orderId);
        List<CommissionRecord> records = recordStore.findActiveByOrderId(orderId);
        for (CommissionRecord record : records) {
            cancelRecord(record);
        }
    }

    private void validateRelationInput(Long userId, Long parentUserId) {
        if (userId == null || parentUserId == null || parentUserId <= 0) {
            throw new IllegalArgumentException("invalid relation input");
        }
        if (userId.equals(parentUserId)) {
            throw new IllegalArgumentException("userId equals parentUserId");
        }
    }

    private void validateOrderInput(Long orderId, Long userId, BigDecimal payAmount, LocalDateTime availableAt) {
        if (orderId == null || userId == null || availableAt == null) {
            throw new IllegalArgumentException("invalid order input");
        }
        if (payAmount == null || payAmount.signum() <= 0) {
            throw new IllegalArgumentException("invalid pay amount");
        }
    }

    private void validateTime(LocalDateTime time) {
        if (time == null) {
            throw new IllegalArgumentException("invalid time");
        }
    }

    private void validateOrderId(Long orderId) {
        if (orderId == null) {
            throw new IllegalArgumentException("invalid order id");
        }
    }

    private void ensureRelationNotChanged(CommissionRelation existing, Long parentUserId) {
        if (existing == null) {
            return;
        }
        if (!existing.getParentUserId().equals(parentUserId)) {
            throw new IllegalStateException("relation already exists");
        }
    }

    private void ensureOrderNotCalculated(Long orderId) {
        if (recordStore.countActiveByOrderId(orderId) > 0) {
            throw new IllegalStateException("commission already calculated");
        }
    }

    private CommissionRelation buildRelation(Long userId, Long parentUserId) {
        CommissionRelation parent = relationStore.findByUserId(parentUserId);
        int parentDepth = parent == null || parent.getDepth() == null ? 1 : parent.getDepth();
        CommissionRelation record = new CommissionRelation();
        record.setUserId(userId);
        record.setParentUserId(parentUserId);
        record.setDepth(parentDepth + 1);
        LocalDateTime now = timeProvider.now();
        record.setCreatedAt(now);
        record.setUpdatedAt(now);
        return record;
    }

    private List<Long> loadUplines(Long userId, int maxLevels) {
        List<Long> uplines = new ArrayList<>();
        Long current = userId;
        int depth = 0;
        while (depth < maxLevels) {
        CommissionRelation relation = relationStore.findByUserId(current);
            if (relation == null || relation.getParentUserId() == null) {
                break;
            }
            Long parentId = relation.getParentUserId();
            uplines.add(parentId);
            current = parentId;
            depth++;
        }
        return uplines;
    }

    private void createCommissionRecords(Long orderId, Long userId, BigDecimal payAmount,
            LocalDateTime availableAt, List<Long> uplines, CommissionConfig config) {
        if (uplines.isEmpty()) {
            return;
        }
        BigDecimal commissionTotal = payAmount.multiply(config.getBuyRate());
        List<BigDecimal> rates = config.getLevelRates();
        for (int i = 0; i < uplines.size(); i++) {
            if (i >= rates.size()) {
                return;
            }
            createCommissionRecord(orderId, userId, uplines.get(i), i, commissionTotal, rates.get(i), availableAt);
        }
    }

    private void createCommissionRecord(Long orderId, Long userId, Long uplineId, int index,
            BigDecimal commissionTotal, BigDecimal rate, LocalDateTime availableAt) {
        if (rate == null || rate.signum() <= 0) {
            return;
        }
        BigDecimal amount = commissionTotal.multiply(rate);
        if (amount.signum() <= 0) {
            return;
        }
        CommissionRecord record = new CommissionRecord();
        record.setOrderId(orderId);
        record.setUserId(uplineId);
        record.setFromUserId(userId);
        record.setLevel(index + 1);
        record.setBusinessKey("UPLINE:" + orderId + ":" + uplineId + ":" + (index + 1));
        record.setSourceType("UPLINE");
        record.setAmount(amount);
        record.setStatus(CommissionRecordStatus.PENDING.name());
        record.setAvailableAt(availableAt);
        LocalDateTime now = timeProvider.now();
        record.setCreatedAt(now);
        record.setUpdatedAt(now);
        recordStore.save(record);
        increaseFrozen(uplineId, amount, now);
    }

    private void settleRecord(CommissionRecord record) {
        LocalDateTime now = timeProvider.now();
        boolean updated = recordStore.updateStatus(record.getId(),
                CommissionRecordStatus.PENDING.name(),
                CommissionRecordStatus.AVAILABLE.name(),
                now);
        if (updated) {
            moveFrozenToAvailable(record.getUserId(), record.getAmount(), now);
        }
    }

    private void cancelRecord(CommissionRecord record) {
        LocalDateTime now = timeProvider.now();
        if (recordStore.updateStatus(record.getId(), record.getStatus(),
                CommissionRecordStatus.CANCELED.name(), now)) {
            adjustAccountForCancel(record, now);
        }
    }

    private void adjustAccountForCancel(CommissionRecord record, LocalDateTime now) {
        String status = record.getStatus();
        if (CommissionRecordStatus.PENDING.name().equals(status)) {
            decreaseFrozen(record.getUserId(), record.getAmount(), now);
            return;
        }
        if (CommissionRecordStatus.AVAILABLE.name().equals(status)) {
            decreaseAvailable(record.getUserId(), record.getAmount(), now);
        }
    }

    private void increaseFrozen(Long userId, BigDecimal amount, LocalDateTime now) {
        CommissionAccount account = ensureAccount(userId, now);
        CommissionAccount updated = cloneAccount(account);
        updated.setTotalAmount(safe(account.getTotalAmount()).add(amount));
        updated.setFrozenAmount(safe(account.getFrozenAmount()).add(amount));
        accountStore.updateBalances(account.getId(), updated, now);
    }

    private void moveFrozenToAvailable(Long userId, BigDecimal amount, LocalDateTime now) {
        CommissionAccount account = ensureAccount(userId, now);
        CommissionAccount updated = cloneAccount(account);
        updated.setFrozenAmount(safe(account.getFrozenAmount()).subtract(amount).max(BigDecimal.ZERO));
        updated.setAvailableAmount(safe(account.getAvailableAmount()).add(amount));
        accountStore.updateBalances(account.getId(), updated, now);
    }

    private void decreaseFrozen(Long userId, BigDecimal amount, LocalDateTime now) {
        CommissionAccount account = ensureAccount(userId, now);
        CommissionAccount updated = cloneAccount(account);
        updated.setFrozenAmount(safe(account.getFrozenAmount()).subtract(amount).max(BigDecimal.ZERO));
        updated.setTotalAmount(safe(account.getTotalAmount()).subtract(amount).max(BigDecimal.ZERO));
        accountStore.updateBalances(account.getId(), updated, now);
    }

    private void decreaseAvailable(Long userId, BigDecimal amount, LocalDateTime now) {
        CommissionAccount account = ensureAccount(userId, now);
        CommissionAccount updated = cloneAccount(account);
        updated.setAvailableAmount(safe(account.getAvailableAmount()).subtract(amount).max(BigDecimal.ZERO));
        updated.setTotalAmount(safe(account.getTotalAmount()).subtract(amount).max(BigDecimal.ZERO));
        accountStore.updateBalances(account.getId(), updated, now);
    }

    private CommissionAccount ensureAccount(Long userId, LocalDateTime now) {
        CommissionAccount account = accountStore.findByUserId(userId);
        if (account != null) {
            return account;
        }
        CommissionAccount record = new CommissionAccount();
        record.setUserId(userId);
        record.setTotalAmount(BigDecimal.ZERO);
        record.setAvailableAmount(BigDecimal.ZERO);
        record.setFrozenAmount(BigDecimal.ZERO);
        record.setCreatedAt(now);
        record.setUpdatedAt(now);
        accountStore.save(record);
        return accountStore.findByUserId(userId);
    }

    private CommissionAccount cloneAccount(CommissionAccount account) {
        CommissionAccount record = new CommissionAccount();
        record.setId(account.getId());
        record.setUserId(account.getUserId());
        record.setTotalAmount(account.getTotalAmount());
        record.setAvailableAmount(account.getAvailableAmount());
        record.setFrozenAmount(account.getFrozenAmount());
        record.setCreatedAt(account.getCreatedAt());
        record.setUpdatedAt(account.getUpdatedAt());
        return record;
    }

    private BigDecimal safe(BigDecimal value) {
        return value == null ? BigDecimal.ZERO : value;
    }
}
