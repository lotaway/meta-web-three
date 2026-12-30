package com.metawebthree.user.application;

import com.metawebthree.user.domain.model.MemberAddress;
import com.metawebthree.user.domain.repository.MemberAddressRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import java.util.List;

@Service
@RequiredArgsConstructor
public class MemberAddressApplicationService {

    private final MemberAddressRepository addressRepository;

    public void addAddress(Long memberId, MemberAddress address) {
        validateId(memberId);
        validateAddress(address);
        address.setId(null);
        address.setMemberId(memberId);
        handleDefaultLogic(address);
        addressRepository.save(address);
    }

    public void updateAddress(Long memberId, MemberAddress address) {
        validateId(memberId);
        validateId(address.getId());
        validateAddress(address);
        if (addressRepository.findByIdAndMemberId(address.getId(), memberId).isEmpty()) {
            throw new IllegalArgumentException("Address not found");
        }
        address.setMemberId(memberId);
        handleDefaultLogic(address);
        addressRepository.save(address);
    }

    public List<MemberAddress> listAddresses(Long memberId) {
        validateId(memberId);
        return addressRepository.findByMemberId(memberId);
    }

    public MemberAddress getAddressById(Long id, Long memberId) {
        validateId(id);
        validateId(memberId);
        return addressRepository.findByIdAndMemberId(id, memberId).orElse(null);
    }

    public void removeAddress(Long id, Long memberId) {
        validateId(id);
        validateId(memberId);
        if (!addressRepository.deleteByIdAndMemberId(id, memberId)) {
            throw new IllegalArgumentException("Address not found");
        }
    }

    private void handleDefaultLogic(MemberAddress address) {
        if (address.isDefaultStatus()) {
            addressRepository.clearDefaultStatus(address.getMemberId());
        }
    }

    private void validateAddress(MemberAddress address) {
        if (address == null || address.getName() == null || address.getPhoneNumber() == null) {
            throw new IllegalArgumentException("Address name and phone number are required");
        }
    }

    private void validateId(Long id) {
        if (id == null || id <= 0) {
            throw new IllegalArgumentException("Invalid address or member identity");
        }
    }
}
